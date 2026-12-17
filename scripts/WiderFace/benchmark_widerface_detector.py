from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark yolov8n_widerface_300.pt on RAF-DB benchmark images.")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def load_gt_rows(image_root: Path, label_root: Path) -> list[dict]:
    image_paths = sorted(image_root.rglob("*.jpg"))
    rows: list[dict] = []
    for image_path in image_paths:
        label_path = label_root / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for {image_path.name}: {label_path}")
        with Image.open(image_path) as image:
            width, height = image.size
        values = label_path.read_text(encoding="utf-8").strip().split()
        if len(values) != 5:
            raise ValueError(f"Unexpected YOLO label in {label_path}: {values}")
        _, cx, cy, bw, bh = values
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        gt_x1 = (cx - bw / 2.0) * width
        gt_y1 = (cy - bh / 2.0) * height
        gt_x2 = (cx + bw / 2.0) * width
        gt_y2 = (cy + bh / 2.0) * height
        rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path.resolve()),
                "width": width,
                "height": height,
                "gt_box": (gt_x1, gt_y1, gt_x2, gt_y2),
            }
        )
    return rows


def iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def evaluate_combo(model: YOLO, rows: list[dict], batch_size: int, device: str, imgsz: int, conf: float) -> dict:
    matched_03 = 0
    matched_05 = 0
    missing = 0
    best_ious: list[float] = []
    results_csv_rows: list[dict] = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        image_paths = [row["image_path"] for row in batch_rows]
        results = model.predict(
            source=image_paths,
            device=device,
            imgsz=imgsz,
            conf=conf,
            iou=0.7,
            max_det=20,
            agnostic_nms=False,
            verbose=False,
        )
        for row, result in zip(batch_rows, results):
            gt_box = row["gt_box"]
            best_iou = 0.0
            best_conf = None
            best_box = None
            boxes = result.boxes
            if boxes is None or len(boxes) == 0:
                missing += 1
            else:
                for coords, det_conf in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
                    pred_box = tuple(coords)
                    current_iou = iou_xyxy(gt_box, pred_box)
                    if current_iou > best_iou:
                        best_iou = current_iou
                        best_conf = float(det_conf)
                        best_box = pred_box
            if best_iou >= 0.3:
                matched_03 += 1
            if best_iou >= 0.5:
                matched_05 += 1
            best_ious.append(best_iou)
            results_csv_rows.append(
                {
                    "image_name": row["image_name"],
                    "best_iou": round(best_iou, 6),
                    "best_conf": round(best_conf, 6) if best_conf is not None else "",
                    "matched_iou_03": best_iou >= 0.3,
                    "matched_iou_05": best_iou >= 0.5,
                    "best_box": "" if best_box is None else ",".join(f"{v:.2f}" for v in best_box),
                }
            )
    total = len(rows)
    best_ious_sorted = sorted(best_ious)
    return {
        "imgsz": imgsz,
        "conf": conf,
        "num_images": total,
        "num_missing_detections": missing,
        "recall_iou_03": round(matched_03 / total, 6),
        "recall_iou_05": round(matched_05 / total, 6),
        "mean_best_iou": round(sum(best_ious) / total, 6),
        "median_best_iou": round(best_ious_sorted[len(best_ious_sorted) // 2], 6),
        "rows": results_csv_rows,
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_gt_rows(args.image_root.resolve(), args.label_root.resolve())
    model = YOLO(str(args.model.resolve()))

    combos = [
        {"imgsz": 640, "conf": 0.25},
        {"imgsz": 640, "conf": 0.10},
        {"imgsz": 640, "conf": 0.05},
        {"imgsz": 960, "conf": 0.10},
        {"imgsz": 960, "conf": 0.05},
        {"imgsz": 1280, "conf": 0.05},
        {"imgsz": 1280, "conf": 0.01},
    ]

    summary_rows: list[dict] = []
    best_result = None
    for combo in combos:
        result = evaluate_combo(
            model=model,
            rows=rows,
            batch_size=args.batch_size,
            device=args.device,
            imgsz=combo["imgsz"],
            conf=combo["conf"],
        )
        key = f"imgsz{combo['imgsz']}_conf{str(combo['conf']).replace('.', '_')}"
        csv_path = output_dir / f"{key}_predictions.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["image_name", "best_iou", "best_conf", "matched_iou_03", "matched_iou_05", "best_box"],
            )
            writer.writeheader()
            writer.writerows(result["rows"])
        del result["rows"]
        result["predictions_csv"] = str(csv_path)
        summary_rows.append(result)
        if best_result is None or (result["recall_iou_03"], result["mean_best_iou"]) > (
            best_result["recall_iou_03"],
            best_result["mean_best_iou"],
        ):
            best_result = result
        print(json.dumps(result, ensure_ascii=False))

    summary = {"model": str(args.model.resolve()), "image_root": str(args.image_root.resolve()), "runs": summary_rows, "best": best_result}
    (output_dir / "sweep_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
