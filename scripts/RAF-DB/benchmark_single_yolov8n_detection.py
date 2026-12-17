from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from ultralytics import YOLO


CLASS_NAMES = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark one-step YOLOv8n emotion detection on RAF-DB benchmark data.")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def load_rows(image_root: Path, label_root: Path) -> list[dict]:
    rows: list[dict] = []
    for image_path in sorted(image_root.glob("*.jpg")):
        label_path = label_root / f"{image_path.stem}.txt"
        values = label_path.read_text(encoding="utf-8").strip().split()
        if len(values) != 5:
            raise ValueError(f"Unexpected label format in {label_path}: {values}")
        class_id = int(values[0])
        rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path.resolve()),
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "gt_xywhn": [float(v) for v in values[1:]],
            }
        )
    if not rows:
        raise ValueError(f"No jpg images found under {image_root}")
    return rows


def check_model_class_order(model: YOLO) -> None:
    # 标签文件的类别编号是 RAF-DB 顺序 (CLASS_NAMES)。模型 names 必须同序，
    # 否则按名字比对会整体错位（旧权重 names 是字母序，曾导致 0.58 的错误结论）。
    model_names = [str(model.names[i]).strip().lower() for i in range(len(model.names))]
    if model_names != CLASS_NAMES:
        raise ValueError(
            f"Model class order {model_names} != RAF-DB label order {CLASS_NAMES}. "
            "Use models/RAF-DB/rafdb_single_yolov8n_detection_namesfixed.pt or fix model.names first."
        )


def xywhn_to_xyxy(box: list[float], width: int, height: int) -> list[float]:
    xc, yc, w, h = box
    return [(xc - w / 2) * width, (yc - h / 2) * height, (xc + w / 2) * width, (yc + h / 2) * height]


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def evaluate_combo(model: YOLO, rows: list[dict], imgsz: int, conf: float, batch_size: int, device: str) -> tuple[dict, list[dict]]:
    total = len(rows)
    success = 0
    top1_correct = 0
    top1_iou_correct = 0
    no_detection = 0
    per_class_total = Counter(row["class_name"] for row in rows)
    per_class_success = Counter()
    per_class_top1 = Counter()
    out_rows: list[dict] = []

    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        image_paths = [row["image_path"] for row in batch_rows]
        results = model.predict(
            source=image_paths,
            imgsz=imgsz,
            conf=conf,
            device=device,
            verbose=False,
            batch=batch_size,
            max_det=20,
        )
        for row, result in zip(batch_rows, results):
            boxes = result.boxes
            predicted_names: list[str] = []
            best_conf = None
            top1_name = ""
            top1_iou = 0.0
            if boxes is not None and len(boxes) > 0:
                confs = boxes.conf.cpu().tolist()
                clss = boxes.cls.cpu().tolist()
                predicted_names = [str(result.names[int(cls_id)]).strip().lower() for cls_id in clss]
                best_index = max(range(len(confs)), key=lambda i: confs[i])
                best_conf = float(confs[best_index])
                top1_name = predicted_names[best_index]
                img_h, img_w = result.orig_shape
                gt_box = xywhn_to_xyxy(row["gt_xywhn"], img_w, img_h)
                top1_iou = box_iou(boxes.xyxy[best_index].cpu().tolist(), gt_box)
            else:
                no_detection += 1

            is_success = row["class_name"] in predicted_names
            if is_success:
                success += 1
                per_class_success[row["class_name"]] += 1
            is_top1 = top1_name == row["class_name"]
            if is_top1:
                top1_correct += 1
                per_class_top1[row["class_name"]] += 1
                if top1_iou >= 0.5:
                    top1_iou_correct += 1

            out_rows.append(
                {
                    "image_name": row["image_name"],
                    "target": row["class_name"],
                    "num_detections": 0 if boxes is None else len(boxes),
                    "top1_prediction": top1_name,
                    "top1_iou": round(top1_iou, 4),
                    "predicted_classes": ";".join(predicted_names),
                    "best_conf": "" if best_conf is None else round(best_conf, 6),
                    "top1_correct": is_top1,
                    "success": is_success,
                }
            )

    metrics = {
        "num_images": total,
        "top1_accuracy": round(top1_correct / total, 6),
        "top1_iou50_accuracy": round(top1_iou_correct / total, 6),
        "success_accuracy": round(success / total, 6),
        "num_no_detection": no_detection,
        "per_class_top1_accuracy": {
            class_name: round(per_class_top1[class_name] / per_class_total[class_name], 6)
            for class_name in CLASS_NAMES
        },
        "per_class_success_accuracy": {
            class_name: round(per_class_success[class_name] / per_class_total[class_name], 6)
            for class_name in CLASS_NAMES
        },
    }
    return metrics, out_rows


def main() -> None:
    args = parse_args()
    image_root = args.image_root.resolve()
    label_root = args.label_root.resolve()
    model_path = args.model.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(image_root, label_root)
    model = YOLO(str(model_path))
    check_model_class_order(model)

    combos = [
        {"imgsz": 640, "conf": 0.25},
        {"imgsz": 640, "conf": 0.10},
        {"imgsz": 640, "conf": 0.05},
        {"imgsz": 960, "conf": 0.10},
        {"imgsz": 960, "conf": 0.05},
        {"imgsz": 1280, "conf": 0.05},
        {"imgsz": 1280, "conf": 0.01},
    ]

    all_runs: list[dict] = []
    best_run = None
    for combo in combos:
        metrics, pred_rows = evaluate_combo(
            model=model,
            rows=rows,
            imgsz=combo["imgsz"],
            conf=combo["conf"],
            batch_size=args.batch_size,
            device=args.device,
        )
        run_name = f"imgsz{combo['imgsz']}__conf{str(combo['conf']).replace('.', '_')}"
        csv_path = output_dir / f"{run_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "image_name",
                    "target",
                    "num_detections",
                    "top1_prediction",
                    "top1_iou",
                    "predicted_classes",
                    "best_conf",
                    "top1_correct",
                    "success",
                ],
            )
            writer.writeheader()
            writer.writerows(pred_rows)
        run_info = {
            "run_name": run_name,
            "imgsz": combo["imgsz"],
            "conf": combo["conf"],
            **metrics,
            "predictions_csv": str(csv_path),
        }
        all_runs.append(run_info)
        # 以严格 top-1（最高置信度框）排序；success_accuracy 是任一框命中，过于宽松，仅作参考
        if best_run is None or (
            run_info["top1_accuracy"],
            -run_info["num_no_detection"],
        ) > (
            best_run["top1_accuracy"],
            -best_run["num_no_detection"],
        ):
            best_run = run_info
        print(json.dumps(run_info, ensure_ascii=False))

    summary = {
        "image_root": str(image_root),
        "label_root": str(label_root),
        "model": str(model_path),
        "scoring_rule": (
            "top1_accuracy: class of the highest-confidence box is correct (primary). "
            "top1_iou50_accuracy: top1 correct and that box has IoU>=0.5 with the official face box. "
            "success_accuracy: any of up to 20 boxes has the correct class (lenient, reference only)."
        ),
        "runs": all_runs,
        "best": best_run,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
