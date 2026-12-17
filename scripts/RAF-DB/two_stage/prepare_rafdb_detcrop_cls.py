"""从统一划分 splits/rafdb_split_v1.csv 生成"检测器裁脸"分类数据集（Ultralytics classify 格式）。

裁脸来源（每张图）:
  1. WiderFace 检测器在原图上检测（imgsz 640, conf 0.05）。
  2. 选与官方人脸框 IoU 最大的检测框；IoU >= 0.40 则用它裁（source=det_matched）。
     这样训练标签对应的就是被标注的那张脸，同时裁法/框的风格与推理时一致。
  3. 否则退回官方框（source=official_fallback），保证标签不错。
  每张图都额外记录"置信度最高的框"及其与官方框的 IoU，供分析用。

test 也按同样规则生成，只用于"分类器单独上限"诊断；正式的两阶段成绩用
benchmark_two_stage_detcrop.py（推理规则: 只取置信度最高的框，不看官方框）。

输出（默认在原始工作区，不进整理包）:
  <rafdb_root>/two_stage_detcrop/data/rafdb_detcrop_m20_224/{train,val,test}/<class>/<image>.jpg
  manifest.csv, summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

from PIL import Image

import detcrop_common as dc


def parse_args() -> argparse.Namespace:
    paths = dc.load_paths()
    default_out = paths["rafdb_root"] / "two_stage_detcrop" / "data" / f"rafdb_detcrop_m{int(dc.CROP_MARGIN * 100)}_{dc.CROP_SIZE}"
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", type=Path, default=default_out)
    p.add_argument("--detector", type=Path, default=dc.DEFAULT_DETECTOR)
    p.add_argument("--margin", type=float, default=dc.CROP_MARGIN)
    p.add_argument("--size", type=int, default=dc.CROP_SIZE)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--device", default="0")
    p.add_argument("--limit", type=int, default=0, help="只处理前 N 张（调试用）")
    p.add_argument("--overwrite", action="store_true", help="输出目录已存在时允许覆盖")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from ultralytics import YOLO

    paths = dc.load_paths()
    image_dir = paths["rafdb_original_images"]
    bbox_dir = paths["rafdb_bbox_dir"]
    rows = dc.load_split()
    if args.limit:
        rows = rows[: args.limit]

    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise SystemExit(f"{out} 已存在且非空，加 --overwrite 才会覆盖")
    out.mkdir(parents=True, exist_ok=True)

    detector = YOLO(str(args.detector.resolve()))
    t0 = time.time()
    sources = [str(image_dir / r["image_name"]) for r in rows]
    detections = dc.detect(detector, sources, conf=dc.DET_CONF, batch=args.batch, device=args.device)
    print(f"detector done: {len(rows)} images in {time.time() - t0:.0f}s")

    manifest = []
    for i, (row, (boxes, confs)) in enumerate(zip(rows, detections), start=1):
        official = dc.read_official_bbox(bbox_dir, row["image_name"])
        ious = [dc.box_iou(b, official) for b in boxes]
        best_j = max(range(len(ious)), key=lambda j: ious[j]) if ious else -1
        if best_j >= 0 and ious[best_j] >= dc.MATCH_IOU:
            used_box, source = tuple(boxes[best_j]), "det_matched"
            used_conf, used_iou = float(confs[best_j]), float(ious[best_j])
        else:
            used_box, source = official, "official_fallback"
            used_conf, used_iou = "", 1.0

        with Image.open(image_dir / row["image_name"]) as im:
            im = im.convert("RGB")
            crop = dc.crop_face(im, used_box, margin=args.margin, size=args.size)
            crop_region = dc.square_crop_box(used_box, im.width, im.height, args.margin)
        dst = out / row["split"] / row["class_name"] / row["image_name"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        crop.save(dst, quality=95)

        manifest.append({
            "image_name": row["image_name"],
            "split": row["split"],
            "class_name": row["class_name"],
            "class_index": row["class_index"],
            "source": source,
            "num_dets": len(boxes),
            "used_box": " ".join(f"{v:.1f}" for v in used_box),
            "used_conf": used_conf if used_conf == "" else round(used_conf, 4),
            "used_iou_vs_official": round(used_iou, 4),
            "top1_conf": round(float(confs[0]), 4) if len(confs) else "",
            "top1_iou_vs_official": round(ious[0], 4) if ious else "",
            "crop_region": " ".join(str(v) for v in crop_region),
        })
        if i % 2000 == 0:
            print(f"cropped {i}/{len(rows)}")

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader()
        w.writerows(manifest)

    summary = {
        "split_source": "splits/rafdb_split_v1.csv",
        "detector": str(args.detector.resolve()),
        "det_imgsz": dc.DET_IMGSZ, "det_conf": dc.DET_CONF, "match_iou": dc.MATCH_IOU,
        "crop_margin": args.margin, "crop_size": args.size,
        "num_images": len(manifest),
        "per_split": {},
        "seconds": round(time.time() - t0, 1),
    }
    for split in ["train", "val", "test"]:
        items = [m for m in manifest if m["split"] == split]
        if not items:
            continue
        top1_ok = sum(1 for m in items if m["top1_iou_vs_official"] != "" and m["top1_iou_vs_official"] >= 0.5)
        summary["per_split"][split] = {
            "num_images": len(items),
            "classes": dict(Counter(m["class_name"] for m in items)),
            "source": dict(Counter(m["source"] for m in items)),
            "no_detection": sum(1 for m in items if m["num_dets"] == 0),
            "multi_detection": sum(1 for m in items if m["num_dets"] > 1),
            "top1_box_iou50_rate": round(top1_ok / len(items), 6),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
