"""把检测器裁脸数据（只含 train/val，不含 test）和 Colab 脚本打包成一个上传目录。

输出: <rafdb_root>/two_stage_detcrop/colab_upload/
    rafdb_detcrop_m20_224.zip      数据（train/val + manifest/summary + bundle_check.json）
    colab_train_detcrop.py         训练脚本
    colab_train_detcrop.ipynb      notebook
把这个目录里的 3 个文件上传到 Google Drive 的 MyDrive/rafdb_two_stage/ 即可。
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import detcrop_common as dc  # noqa: E402

NAME = f"rafdb_detcrop_m{int(dc.CROP_MARGIN * 100)}_{dc.CROP_SIZE}"


def main() -> None:
    paths = dc.load_paths()
    data_dir = paths["rafdb_root"] / "two_stage_detcrop" / "data" / NAME
    out = paths["rafdb_root"] / "two_stage_detcrop" / "colab_upload"
    out.mkdir(parents=True, exist_ok=True)

    # 和统一划分核对一遍再打包
    split = [r for r in dc.load_split() if r["split"] in ("train", "val")]
    expected = {(r["split"], r["class_name"], r["image_name"]) for r in split}
    found = {(p.parts[-3], p.parts[-2], p.name) for s in ("train", "val") for p in (data_dir / s).glob("*/*.jpg")}
    if expected != found:
        raise SystemExit(f"与 splits/rafdb_split_v1.csv 不一致: 缺 {len(expected - found)}，多 {len(found - expected)}")
    counts: dict[str, dict[str, int]] = {}
    for s, c, _ in sorted(found):
        counts.setdefault(s, Counter())[c] += 1
    check = {"name": NAME, "split_source": "splits/rafdb_split_v1.csv", "counts": {k: dict(v) for k, v in counts.items()}}

    zpath = out / f"{NAME}.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_STORED) as zf:
        for s in ("train", "val"):
            for p in sorted((data_dir / s).glob("*/*.jpg")):
                zf.write(p, f"{NAME}/{s}/{p.parent.name}/{p.name}")
        for extra in ("manifest.csv", "summary.json"):
            zf.write(data_dir / extra, f"{NAME}/{extra}")
        zf.writestr(f"{NAME}/bundle_check.json", json.dumps(check, indent=2))
    for f in ("colab_train_detcrop.py", "colab_train_detcrop.ipynb"):
        shutil.copy(HERE / f, out / f)
    print(json.dumps(check["counts"], indent=2))
    print(f"zip: {zpath} ({zpath.stat().st_size / 2**20:.0f} MB)")
    print(f"上传目录: {out}")


if __name__ == "__main__":
    main()
