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
    parser = argparse.ArgumentParser(description="Benchmark yolov8n-cls cropped-face model on RAF-DB benchmark data.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def load_rows(dataset_root: Path) -> list[dict]:
    rows: list[dict] = []
    for class_name in CLASS_NAMES:
        class_dir = dataset_root / class_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")
        for image_path in sorted(class_dir.glob("*.jpg")):
            rows.append(
                {
                    "image_name": image_path.name,
                    "image_path": str(image_path.resolve()),
                    "class_name": class_name,
                }
            )
    if not rows:
        raise ValueError(f"No jpg images found under {dataset_root}")
    return rows


def evaluate_combo(model: YOLO, rows: list[dict], imgsz: int, augment: bool, batch_size: int, device: str) -> tuple[dict, list[dict]]:
    total = len(rows)
    correct = 0
    per_class_total = Counter(row["class_name"] for row in rows)
    per_class_correct = Counter()
    out_rows: list[dict] = []

    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        image_paths = [row["image_path"] for row in batch_rows]
        results = model.predict(
            source=image_paths,
            imgsz=imgsz,
            augment=augment,
            device=device,
            verbose=False,
            batch=batch_size,
        )
        for row, result in zip(batch_rows, results):
            pred_name = str(result.names[int(result.probs.top1)]).strip().lower()
            conf = float(result.probs.top1conf)
            is_correct = pred_name == row["class_name"]
            if is_correct:
                correct += 1
                per_class_correct[row["class_name"]] += 1
            out_rows.append(
                {
                    "image_name": row["image_name"],
                    "target": row["class_name"],
                    "prediction": pred_name,
                    "confidence": round(conf, 6),
                    "correct": is_correct,
                }
            )

    metrics = {
        "num_images": total,
        "accuracy": round(correct / total, 6),
        "per_class_accuracy": {
            class_name: round(per_class_correct[class_name] / per_class_total[class_name], 6)
            for class_name in CLASS_NAMES
        },
    }
    return metrics, out_rows


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    model_path = args.model.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(dataset_root)
    model = YOLO(str(model_path))

    combos = [
        {"imgsz": 100, "augment": False},
        {"imgsz": 100, "augment": True},
        {"imgsz": 128, "augment": False},
        {"imgsz": 128, "augment": True},
        {"imgsz": 160, "augment": False},
        {"imgsz": 160, "augment": True},
    ]

    all_runs: list[dict] = []
    best_run = None
    for combo in combos:
        metrics, pred_rows = evaluate_combo(
            model=model,
            rows=rows,
            imgsz=combo["imgsz"],
            augment=combo["augment"],
            batch_size=args.batch_size,
            device=args.device,
        )
        run_name = f"imgsz{combo['imgsz']}__augment_{'on' if combo['augment'] else 'off'}"
        csv_path = output_dir / f"{run_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["image_name", "target", "prediction", "confidence", "correct"])
            writer.writeheader()
            writer.writerows(pred_rows)
        run_info = {
            "run_name": run_name,
            "imgsz": combo["imgsz"],
            "augment": combo["augment"],
            **metrics,
            "predictions_csv": str(csv_path),
        }
        all_runs.append(run_info)
        if best_run is None or run_info["accuracy"] > best_run["accuracy"]:
            best_run = run_info
        print(json.dumps(run_info, ensure_ascii=False))

    summary = {
        "dataset_root": str(dataset_root),
        "model": str(model_path),
        "runs": all_runs,
        "best": best_run,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
