"""Colab 批量训练: 在"检测器裁脸"数据上训练多个分类器（真两阶段的第二阶段）。

工作目录 ROOT 默认就是本脚本所在的文件夹（数据 zip 放在同一文件夹）。挂不挂 Google Drive 都能用:
  - 不挂 Drive: 把文件上传到 /content/rafdb_two_stage/，ROOT 就是它。VM 回收后结果会丢，每跑完一个任务就下载 export/。
  - 挂 Drive:   把文件放在 MyDrive/rafdb_two_stage/，断线重连后能续训。

在 Colab 里:
    !python /content/rafdb_two_stage/colab_train_detcrop.py            # 跑默认任务表
    !python .../colab_train_detcrop.py --runs v8n_s0 v8s_s0            # 只跑指定任务
    !python .../colab_train_detcrop.py --list                          # 看任务表和完成情况

特点:
  - 数据 zip 复制到 /content/data 本地盘再解压（Drive 上直接读很慢）。
  - 训练输出写在 ROOT/runs/（每个 epoch 存 last.pt），重新运行同一命令会自动 resume，
    已完成的任务自动跳过。
  - 每个任务结束后把 best.pt 复制到 ROOT/export/<任务名>_best.pt，并写 export/summary.json。
    下载 export/ 回本机，用 benchmark_two_stage_detcrop.py 在 val 选参数、test 只跑一次。

超参数与主线原图分类一致（epochs 300, batch 64, optimizer auto, deterministic），只有 imgsz=224（裁脸尺寸），
patience=50。test 不参与训练和选模型（Ultralytics 按 val top1 选 best.pt）。
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parent  # 脚本所在文件夹
DATA_ZIP_NAME = "rafdb_detcrop_m20_224.zip"
# make_colab_bundle.py 2026-11-04 生成的 zip；重新打包后要同步更新这两个值
EXPECTED_ZIP_BYTES = 205412523
EXPECTED_ZIP_MD5 = "0f64c7dc2f9c8d5c19645c818085b119"
LOCAL_DATA_ROOT = Path("/content/data")
DATA_DIR_NAME = "rafdb_detcrop_m20_224"
ULTRALYTICS_VERSION = "8.4.13"  # 与本机 yolo 环境一致

COMMON = dict(imgsz=224, epochs=300, patience=50, batch=64, optimizer="auto", deterministic=True,
              pretrained=True, amp=True, plots=True)

# 任务表: 名字 -> (底座权重, 额外参数)。按顺序执行，前面的优先级高。
RUNS: dict[str, tuple[str, dict]] = {
    # 1. 主对照: 与原图分类主线同底座，直接回答"裁脸两阶段 vs 原图分类"
    "v8n_s0": ("yolov8n-cls.pt", {"seed": 0}),
    # 2. 更大的底座
    "v8s_s0": ("yolov8s-cls.pt", {"seed": 0}),
    "y11n_s0": ("yolo11n-cls.pt", {"seed": 0}),
    "y11s_s0": ("yolo11s-cls.pt", {"seed": 0}),
    # 3. 主对照的另外两个 seed，用来估计随机波动（val/test 差 0.5 个点以内可能只是噪声）
    "v8n_s1": ("yolov8n-cls.pt", {"seed": 1}),
    "v8n_s2": ("yolov8n-cls.pt", {"seed": 2}),
    # 4. 可选（默认不跑，用 --runs 指定）: 中等模型 / 原图分类主线的 seed 复现
    "v8m_s0": ("yolov8m-cls.pt", {"seed": 0}),
    "y11m_s0": ("yolo11m-cls.pt", {"seed": 0}),
    # 5. 可选: val 最好的 y11s 的另外两个 seed，和 CNN 的 mnv3l_aug_s1/s2 一起看差距是否稳定
    "y11s_s1": ("yolo11s-cls.pt", {"seed": 1}),
    "y11s_s2": ("yolo11s-cls.pt", {"seed": 2}),
}
DEFAULT_RUNS = ["v8n_s0", "v8s_s0", "y11n_s0", "y11s_s0", "v8n_s1", "v8n_s2"]


def sh(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.check_call(cmd)


def ensure_ultralytics() -> None:
    # 用 metadata 查版本，不 import（先 import 旧版再 pip 升级，本进程里仍是旧版）
    from importlib.metadata import PackageNotFoundError, version
    try:
        if version("ultralytics") == ULTRALYTICS_VERSION:
            return
    except PackageNotFoundError:
        pass
    sh([sys.executable, "-m", "pip", "install", "-q", f"ultralytics=={ULTRALYTICS_VERSION}"])


def ensure_data(drive_root: Path, local_root: Path) -> Path:
    data_dir = local_root / DATA_DIR_NAME
    if (data_dir / "train").is_dir() and (data_dir / "val").is_dir():
        return data_dir
    src = drive_root / DATA_ZIP_NAME
    if not src.exists():
        raise SystemExit(f"找不到数据 zip: {src}（先把本机生成的 {DATA_ZIP_NAME} 上传到这里）")
    size = src.stat().st_size
    if size != EXPECTED_ZIP_BYTES:
        raise SystemExit(
            f"{src} 大小是 {size} 字节，应为 {EXPECTED_ZIP_BYTES}（MD5 {EXPECTED_ZIP_MD5}）。\n"
            "多半是上传还没完成或中途失败: 等文件面板底部的上传进度条走完，或删掉重新上传。")
    local_root.mkdir(parents=True, exist_ok=True)
    local_zip = local_root / DATA_ZIP_NAME
    t = time.time()
    shutil.copy(src, local_zip)
    try:
        with zipfile.ZipFile(local_zip) as zf:
            zf.extractall(local_root)
    finally:
        local_zip.unlink(missing_ok=True)
    print(f"data ready at {data_dir} ({time.time() - t:.0f}s)")
    check_data(data_dir)
    return data_dir


def check_data(data_dir: Path) -> None:
    expected = json.loads((data_dir / "bundle_check.json").read_text(encoding="utf-8"))
    for split, classes in expected["counts"].items():
        for cls, n in classes.items():
            got = len(list((data_dir / split / cls).glob("*.jpg")))
            if got != n:
                raise SystemExit(f"数据不完整: {split}/{cls} 有 {got} 张，应为 {n}")
    print("data check ok:", {s: sum(c.values()) for s, c in expected["counts"].items()})


def run_dir(drive_root: Path, name: str) -> Path:
    return drive_root / "runs" / name


def is_done(drive_root: Path, name: str) -> bool:
    return (run_dir(drive_root, name) / "DONE.json").exists()


def best_val_top1(rdir: Path) -> tuple[float | None, int | None, int]:
    path = rdir / "results.csv"
    if not path.exists():
        return None, None, 0
    with path.open() as f:
        rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
    if not rows:
        return None, None, 0
    best = max(rows, key=lambda r: float(r["metrics/accuracy_top1"]))
    return float(best["metrics/accuracy_top1"]), int(float(best["epoch"])), len(rows)


def train_one(drive_root: Path, data_dir: Path, name: str, workers: int, epochs: int | None = None) -> None:
    from ultralytics import YOLO

    base, extra = RUNS[name]
    rdir = run_dir(drive_root, name)
    last = rdir / "weights" / "last.pt"
    t = time.time()
    if last.exists():
        print(f"[{name}] resume from {last}", flush=True)
        try:
            YOLO(str(last)).train(resume=True)
        except AssertionError as e:  # 已训练完但没写 DONE（例如写 DONE 前断线）
            if "nothing to resume" not in str(e):
                raise
            print(f"[{name}] {e}")
    else:
        print(f"[{name}] start: {base} {extra}", flush=True)
        YOLO(base).train(data=str(data_dir), project=str(rdir.parent), name=name, exist_ok=True,
                         workers=workers, device=0, **{**COMMON, **({"epochs": epochs} if epochs else {})}, **extra)

    top1, ep, n = best_val_top1(rdir)
    export = drive_root / "export"
    export.mkdir(parents=True, exist_ok=True)
    best = rdir / "weights" / "best.pt"
    shutil.copy(best, export / f"rafdb_detcrop_m20_224_{name}_best.pt")
    shutil.copy(rdir / "results.csv", export / f"rafdb_detcrop_m20_224_{name}_results.csv")
    if (rdir / "args.yaml").exists():
        shutil.copy(rdir / "args.yaml", export / f"rafdb_detcrop_m20_224_{name}_args.yaml")
    info = {"name": name, "base": base, **extra, "best_val_top1": top1, "best_epoch": ep,
            "epochs_run": n, "session_seconds": round(time.time() - t)}
    (rdir / "DONE.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    write_summary(drive_root)
    print(f"[{name}] done: {info}", flush=True)


def write_summary(drive_root: Path) -> None:
    rows = []
    for name in RUNS:
        done = run_dir(drive_root, name) / "DONE.json"
        if done.exists():
            rows.append(json.loads(done.read_text(encoding="utf-8")))
    (drive_root / "export").mkdir(parents=True, exist_ok=True)
    (drive_root / "export" / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def list_runs(drive_root: Path) -> None:
    for name, (base, extra) in RUNS.items():
        rdir = run_dir(drive_root, name)
        top1, ep, n = best_val_top1(rdir)
        state = "DONE" if is_done(drive_root, name) else ("partial" if n else "-")
        flag = "*" if name in DEFAULT_RUNS else " "
        print(f"{flag} {name:8s} {base:16s} {str(extra):12s} {state:8s} epochs={n:3d} best_val_top1={top1} @ {ep}")
    print("(* = 默认任务)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", "--drive-root", dest="drive_root", type=Path, default=DEFAULT_ROOT,
                   help="工作目录: 放数据 zip，输出 runs/ 和 export/（默认: 脚本所在文件夹）")
    p.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, choices=list(RUNS))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--list", action="store_true")
    p.add_argument("--local-data", type=Path, default=LOCAL_DATA_ROOT, help="解压目标（本地盘）")
    p.add_argument("--epochs", type=int, default=None, help="仅调试用，覆盖 300")
    args = p.parse_args()

    if str(args.drive_root).startswith("/content/drive") and not Path("/content/drive/MyDrive").exists():
        raise SystemExit(f"{args.drive_root} 在 Google Drive 上，但 Drive 没有挂载。"
                         "不用 Drive 的话，把文件放在 /content/rafdb_two_stage/ 并从那里运行脚本。")
    args.drive_root.mkdir(parents=True, exist_ok=True)
    print(f"ROOT = {args.drive_root}")
    if args.list:
        list_runs(args.drive_root)
        return

    ensure_ultralytics()
    data_dir = ensure_data(args.drive_root, args.local_data)
    for name in args.runs:
        if is_done(args.drive_root, name):
            print(f"[{name}] already done, skip")
            continue
        train_one(args.drive_root, data_dir, name, args.workers, args.epochs)
    list_runs(args.drive_root)


if __name__ == "__main__":
    main()
