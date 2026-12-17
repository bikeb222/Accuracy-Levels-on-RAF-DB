"""生成 one-step 表情检测数据（官方人脸框 + 表情类别），并打包 Colab 上传用的 zip。

数据: <rafdb_root>/onestep_p2/data/rafdb_onestep_det_v1/
    images/{train,val,test}/*.jpg   长边大于 640 的图缩到 640（LANCZOS，JPEG 质量 95），其余原样复制
    labels/{train,val,test}/*.txt   "class cx cy w h"（归一化），class 按 RAF-DB 官方顺序
    dataset.yaml / summary.json / bundle_check.json
划分只来自 splits/rafdb_split_v1.csv。

为什么缩图: 训练和评测都用 imgsz 640，长边大于 640 的图反正会被缩到 640。提前缩好，zip 小很多，
Colab 上解码也快。归一化坐标不受缩放影响，标签不用改。

zip（只含 train/val，不含 test）写到 --upload-dir（默认 <rafdb_root>/cnn_baselines/drive_upload_RAF-DB/，
和通宵脚本放在一起，整个文件夹对应 Drive 上的 MyDrive/RAF-DB/）。

    python scripts/RAF-DB/onestep_p2/prepare_onestep_det_v1.py            # 生成数据 + 核对 + 打包
    python scripts/RAF-DB/onestep_p2/prepare_onestep_det_v1.py --no-zip   # 只生成数据
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
from rafdb_protocol import CLASS_NAMES, load_paths, load_split  # noqa: E402

NAME = "rafdb_onestep_det_v1"
MAX_SIDE = 640


def read_box(path: Path, width: int, height: int) -> tuple[float, float, float, float]:
    """官方框 x1 y1 x2 y2（像素）→ 裁到图内 → YOLO 归一化 cx cy w h。和 prepare_rafdb_yolo_detection.py 的算法一致。"""
    x1, y1, x2, y2 = (float(v) for v in path.read_text(encoding="utf-8").split())
    x1 = min(max(x1, 0.0), width - 1.0)
    y1 = min(max(y1, 0.0), height - 1.0)
    x2 = min(max(x2, x1 + 1.0), float(width))
    y2 = min(max(y2, y1 + 1.0), float(height))
    w, h = x2 - x1, y2 - y1
    return (x1 + w / 2) / width, (y1 + h / 2) / height, w / width, h / height


def build(out: Path, paths: dict) -> dict:
    img_src, box_src = paths["rafdb_original_images"], paths["rafdb_bbox_dir"]
    rows = load_split()
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    counts: dict[str, Counter] = {s: Counter() for s in ("train", "val", "test")}
    resized = exif_rotated = 0
    for i, r in enumerate(rows):
        name, split, cls = r["image_name"], r["split"], r["class_index"]
        src = img_src / name
        stem = Path(name).stem
        with Image.open(src) as im:
            w0, h0 = im.size
            if im.getexif().get(0x0112, 1) != 1:  # EXIF 方向标记：cv2 会自动旋转、PIL 不会，出现就要处理
                exif_rotated += 1
            dst = out / "images" / split / name
            if max(w0, h0) > MAX_SIDE:
                r_ = MAX_SIDE / max(w0, h0)
                im.convert("RGB").resize((round(w0 * r_), round(h0 * r_)), Image.Resampling.LANCZOS).save(
                    dst, quality=95)
                resized += 1
            else:
                shutil.copyfile(src, dst)
        cx, cy, bw, bh = read_box(box_src / f"{stem}_boundingbox.txt", w0, h0)
        (out / "labels" / split / f"{stem}.txt").write_text(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n",
                                                            encoding="utf-8")
        counts[split][CLASS_NAMES[cls]] += 1
        if (i + 1) % 2000 == 0:
            print(f"{i + 1}/{len(rows)}", flush=True)
    if exif_rotated:
        raise SystemExit(f"{exif_rotated} 张图带 EXIF 方向标记，cv2 和 PIL 读出来方向不同，先处理再用")
    (out / "dataset.yaml").write_text("\n".join(
        [f"path: {out.as_posix()}", "train: images/train", "val: images/val", "test: images/test", "", "names:"]
        + [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]) + "\n", encoding="utf-8")
    check = {"name": NAME, "split_source": "splits/rafdb_split_v1.csv", "box_source": "official_bbox",
             "class_order": CLASS_NAMES, "max_side": MAX_SIDE,
             "counts": {s: {n: c.get(n, 0) for n in CLASS_NAMES} for s, c in counts.items()}}
    (out / "bundle_check.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    summary = {**check, "num_images": len(rows), "num_resized_to_640": resized}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"done: {len(rows)} 张，其中 {resized} 张缩到长边 {MAX_SIDE}")
    return check


def verify(out: Path, paths: dict) -> None:
    """1) 和统一划分逐张对上；2) test 标签和 benchmark 的官方框检测数据逐张比对。"""
    rows = load_split()
    expected = {(r["split"], Path(r["image_name"]).stem) for r in rows}
    for kind, pat in (("images", "*.jpg"), ("labels", "*.txt")):
        found = {(p.parent.name, p.stem) for p in (out / kind).glob(f"*/{pat}")}
        if found != expected:
            raise SystemExit(f"{kind} 与划分不一致: 缺 {len(expected - found)}，多 {len(found - expected)}")
    ref = paths["rafdb_benchmark_root"] / "detection" / "rafdb_yolo_official_bbox" / "labels" / "test"
    worst, n = 0.0, 0
    for p in sorted((out / "labels" / "test").glob("*.txt")):
        a = [float(v) for v in p.read_text().split()]
        b = [float(v) for v in (ref / p.name).read_text().split()]
        if int(a[0]) != int(b[0]):
            raise SystemExit(f"{p.name} 类别不同: {a[0]} vs {b[0]}")
        worst = max(worst, max(abs(x - y) for x, y in zip(a[1:], b[1:])))
        n += 1
    if worst > 2e-6:
        raise SystemExit(f"test 标签与 benchmark 官方框最大相差 {worst}")
    print(f"核对通过: 与 rafdb_split_v1 逐张一致；test {n} 个标签与 benchmark 官方框一致（最大差 {worst:.1e}）")


def make_zip(out: Path, upload_dir: Path) -> None:
    upload_dir.mkdir(parents=True, exist_ok=True)
    zpath = upload_dir / f"{NAME}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for kind in ("images", "labels"):
            for split in ("train", "val"):
                for p in sorted((out / kind / split).iterdir()):
                    zf.write(p, f"{NAME}/{kind}/{split}/{p.name}")
        for extra in ("bundle_check.json", "summary.json"):
            zf.write(out / extra, f"{NAME}/{extra}")
    md5 = hashlib.md5(zpath.read_bytes()).hexdigest()
    print(f"zip: {zpath}\n  {zpath.stat().st_size} 字节, MD5 {md5}")
    print("  把这个字节数写进 colab_train_onestep_p2.py 的 EXPECTED_ZIP_BYTES")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--no-zip", action="store_true")
    p.add_argument("--upload-dir", type=Path, default=None)
    args = p.parse_args()
    paths = load_paths()
    out = paths["rafdb_root"] / "onestep_p2" / "data" / NAME
    if (out / "bundle_check.json").exists():
        print(f"{out} 已存在，跳过生成（要重新生成就先删掉这个文件夹）")
    else:
        build(out, paths)
    verify(out, paths)
    if not args.no_zip:
        make_zip(out, args.upload_dir or paths["rafdb_root"] / "cnn_baselines" / "drive_upload_RAF-DB")


if __name__ == "__main__":
    main()
