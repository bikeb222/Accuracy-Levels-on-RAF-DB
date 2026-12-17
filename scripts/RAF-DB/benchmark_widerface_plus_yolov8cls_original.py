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
    parser = argparse.ArgumentParser(
        description="Benchmark widerface detector + yolov8n_cls_original with detection-gated emotion success."
    )
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--label-root", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--classifier-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def load_rows(image_root: Path, label_root: Path) -> list[dict]:
    rows: list[dict] = []
    for image_path in sorted(image_root.glob("*.jpg")):
        label_path = label_root / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Missing label for {image_path.name}: {label_path}")
        label_line = label_path.read_text(encoding="utf-8").strip().splitlines()[0].strip()
        class_id = int(label_line.split()[0])
        rows.append(
            {
                "image_name": image_path.name,
                "image_path": str(image_path.resolve()),
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
            }
        )
    if not rows:
        raise ValueError(f"No jpg images found under {image_root}")
    return rows


def run_detector_combo(
    model: YOLO,
    rows: list[dict],
    batch_size: int,
    device: str,
    imgsz: int,
    conf: float,
) -> tuple[dict[str, bool], int]:
    has_detection: dict[str, bool] = {}
    num_no_detection = 0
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
            boxes = result.boxes
            detected = boxes is not None and len(boxes) > 0
            has_detection[row["image_name"]] = detected
            if not detected:
                num_no_detection += 1
    return has_detection, num_no_detection


def run_classifier_combo(
    model: YOLO,
    rows: list[dict],
    batch_size: int,
    device: str,
    imgsz: int,
) -> dict[str, tuple[str, float]]:
    predictions: dict[str, tuple[str, float]] = {}
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        image_paths = [row["image_path"] for row in batch_rows]
        results = model.predict(
            source=image_paths,
            imgsz=imgsz,
            device=device,
            verbose=False,
            batch=batch_size,
        )
        for row, result in zip(batch_rows, results):
            pred_name = str(result.names[int(result.probs.top1)]).strip().lower()
            conf = float(result.probs.top1conf)
            predictions[row["image_name"]] = (pred_name, conf)
    return predictions


def evaluate_combo(
    rows: list[dict],
    detector_hits: dict[str, bool],
    classifier_preds: dict[str, tuple[str, float]],
) -> tuple[dict, list[dict]]:
    total = len(rows)
    success = 0
    no_detection = 0
    per_class_total = Counter(row["class_name"] for row in rows)
    per_class_success = Counter()
    out_rows: list[dict] = []

    for row in rows:
        image_name = row["image_name"]
        detected = detector_hits[image_name]
        pred_name, pred_conf = classifier_preds[image_name]
        is_success = detected and pred_name == row["class_name"]
        if not detected:
            no_detection += 1
        if is_success:
            success += 1
            per_class_success[row["class_name"]] += 1
        out_rows.append(
            {
                "image_name": image_name,
                "target": row["class_name"],
                "detected_face": detected,
                "prediction": pred_name,
                "confidence": round(pred_conf, 6),
                "success": is_success,
            }
        )

    metrics = {
        "num_images": total,
        "success_accuracy": round(success / total, 6),
        "num_no_detection": no_detection,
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
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(image_root, label_root)
    detector_model = YOLO(str(args.detector_model.resolve()))
    classifier_model = YOLO(str(args.classifier_model.resolve()))

    detector_combos = [
        {"imgsz": 640, "conf": 0.25},
        {"imgsz": 640, "conf": 0.10},
        {"imgsz": 640, "conf": 0.05},
        {"imgsz": 960, "conf": 0.10},
        {"imgsz": 960, "conf": 0.05},
        {"imgsz": 1280, "conf": 0.05},
        {"imgsz": 1280, "conf": 0.01},
    ]
    classifier_sizes = [224, 256, 320, 384, 448, 512, 640]

    detector_cache: dict[str, dict[str, object]] = {}
    for combo in detector_combos:
        key = f"det_imgsz{combo['imgsz']}__conf{str(combo['conf']).replace('.', '_')}"
        hits, no_det = run_detector_combo(
            model=detector_model,
            rows=rows,
            batch_size=args.batch_size,
            device=args.device,
            imgsz=combo["imgsz"],
            conf=combo["conf"],
        )
        detector_cache[key] = {
            "imgsz": combo["imgsz"],
            "conf": combo["conf"],
            "hits": hits,
            "num_no_detection": no_det,
        }

    classifier_cache: dict[str, dict[str, object]] = {}
    for imgsz in classifier_sizes:
        key = f"cls_imgsz{imgsz}"
        preds = run_classifier_combo(
            model=classifier_model,
            rows=rows,
            batch_size=args.batch_size,
            device=args.device,
            imgsz=imgsz,
        )
        classifier_cache[key] = {
            "imgsz": imgsz,
            "preds": preds,
        }

    all_runs: list[dict] = []
    best_run = None
    for det_key, det_info in detector_cache.items():
        for cls_key, cls_info in classifier_cache.items():
            metrics, pred_rows = evaluate_combo(
                rows=rows,
                detector_hits=det_info["hits"],  # type: ignore[arg-type]
                classifier_preds=cls_info["preds"],  # type: ignore[arg-type]
            )
            run_name = f"{det_key}__{cls_key}"
            csv_path = output_dir / f"{run_name}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=["image_name", "target", "detected_face", "prediction", "confidence", "success"],
                )
                writer.writeheader()
                writer.writerows(pred_rows)
            run_info = {
                "run_name": run_name,
                "detector_imgsz": det_info["imgsz"],
                "detector_conf": det_info["conf"],
                "classifier_imgsz": cls_info["imgsz"],
                **metrics,
                "predictions_csv": str(csv_path),
            }
            all_runs.append(run_info)
            if best_run is None or (run_info["success_accuracy"], -run_info["num_no_detection"]) > (
                best_run["success_accuracy"],
                -best_run["num_no_detection"],
            ):
                best_run = run_info
            print(json.dumps(run_info, ensure_ascii=False))

    summary = {
        "image_root": str(image_root),
        "label_root": str(label_root),
        "detector_model": str(args.detector_model.resolve()),
        "classifier_model": str(args.classifier_model.resolve()),
        "scoring_rule": "success if at least one face is detected and the original-image classifier predicts the correct emotion class; bbox precision is not required",
        "runs": all_runs,
        "best": best_run,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
