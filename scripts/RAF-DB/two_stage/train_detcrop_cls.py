"""在检测器裁脸数据上训练 YOLOv8n-cls（真两阶段的第二阶段）。

超参数除 imgsz（224，裁脸后的尺寸）和 patience 外，与主线原图分类一致
（configs/RAF-DB/rafdb_yolov8n_cls_original_args.yaml: epochs 300, batch 64, seed 0, deterministic, optimizer auto）。
best.pt 由 Ultralytics 按 val top1 选择；val 来自统一划分，test 不参与训练。

输出: <整理包>/runs/RAF-DB/<name>/
"""
from __future__ import annotations

import argparse
from pathlib import Path

import detcrop_common as dc


def main() -> None:
    paths = dc.load_paths()
    default_data = paths["rafdb_root"] / "two_stage_detcrop" / "data" / f"rafdb_detcrop_m{int(dc.CROP_MARGIN * 100)}_{dc.CROP_SIZE}"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=default_data)
    p.add_argument("--model", type=Path, default=dc.PACKAGE_ROOT / "models" / "pretrained" / "yolov8n-cls.pt")
    p.add_argument("--name", default="rafdb_yolov8n_cls_detcrop_m20_224")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--imgsz", type=int, default=dc.CROP_SIZE)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="0")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    from ultralytics import YOLO

    project = dc.PACKAGE_ROOT / "runs" / "RAF-DB"
    if args.resume:
        model = YOLO(str(project / args.name / "weights" / "last.pt"))
        model.train(resume=True)
        return
    model = YOLO(str(args.model))
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        patience=args.patience,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        device=args.device,
        seed=0,
        deterministic=True,
        pretrained=True,
        amp=True,
        project=str(project),
        name=args.name,
        exist_ok=False,
        plots=True,
    )


if __name__ == "__main__":
    main()
