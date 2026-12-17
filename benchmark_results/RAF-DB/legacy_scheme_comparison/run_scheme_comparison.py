from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

# 整理包: 模型源码统一放在 scripts/RAF-DB/ 下（本文件位于 benchmark_results/RAF-DB/legacy_scheme_comparison/）
ROOT = Path(__file__).resolve().parents[3] / "scripts" / "RAF-DB"
EFF_SRC = ROOT / "EfficientFace" / "src"
MBV3_SRC = ROOT / "MobileNetV3" / "src"
if str(EFF_SRC) not in sys.path:
    sys.path.insert(0, str(EFF_SRC))
if str(MBV3_SRC) not in sys.path:
    sys.path.insert(0, str(MBV3_SRC))

from raf_efficientface.constants import CLASS_NAMES as EFF_CLASS_NAMES
from raf_efficientface.data import build_transforms as build_eff_transforms
from raf_efficientface.modeling import build_model as build_efficientface_model
from raf_mobilenetv3.constants import CLASS_NAMES as MBV3_CLASS_NAMES
from raf_mobilenetv3.modeling import build_model as build_mobilenet_model


CANONICAL_CLASS_NAMES = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral",
]
LABEL_TO_NAME = {index + 1: name for index, name in enumerate(CANONICAL_CLASS_NAMES)}
NAME_TO_INDEX = {name: index for index, name in enumerate(CANONICAL_CLASS_NAMES)}


@dataclass
class DetectionBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a unified comparison across RAF-DB schemes.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--detector-model", type=Path, default=None)
    parser.add_argument("--single-step-model", type=Path, default=None)
    parser.add_argument("--yolo-original-model", type=Path, default=None)
    parser.add_argument("--yolo-cropped-model", type=Path, default=None)
    parser.add_argument("--efficientface-checkpoint", type=Path, default=None)
    parser.add_argument("--mobilenet-checkpoint", type=Path, default=None)
    parser.add_argument("--crop-margin-ratio", type=float, default=0.15)
    return parser.parse_args()


def find_single_path(root: Path, patterns: list[str]) -> Path:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(root.glob(pattern))
    unique_matches = sorted({path.resolve() for path in matches})
    if len(unique_matches) != 1:
        raise FileNotFoundError(f"Expected exactly one match for {patterns}, found {unique_matches}")
    return unique_matches[0]


def locate_default_models(root: Path) -> dict[str, Path | None]:
    single_step = next((root / "single_yolov8n" / "onestep_yolov8n_runs").rglob("weights/best.pt"), None)
    mobilenet_candidates = list((root / "MobileNetV3").rglob("mobilenet_v3_small_*\\checkpoints\\best.pt"))
    mobilenet_checkpoint = None
    for candidate in mobilenet_candidates:
        if "debug" not in str(candidate).lower():
            mobilenet_checkpoint = candidate
            break
    return {
        "detector_model": (root / "yolov8n_widerface_300.pt").resolve(),
        "single_step_model": single_step.resolve() if single_step else None,
        "yolo_original_model": (root / "yolov8n_cls_original" / "yolov8_runs" / "weights" / "best.pt").resolve(),
        "yolo_cropped_model": (
            root / "yolov8n_cls_cropped" / "runs" / "rafdb_yolov8n_cls_100_face_e300" / "weights" / "best.pt"
        ).resolve(),
        "efficientface_checkpoint": (
            root / "EfficientFace" / "runs" / "efficientface_continue30_20260409_094223" / "checkpoints" / "best.pt"
        ).resolve(),
        "mobilenet_checkpoint": mobilenet_checkpoint.resolve() if mobilenet_checkpoint else None,
    }


def canonicalize_name(name: str) -> str:
    text = str(name).strip().lower()
    aliases = {
        "happy": "happiness",
        "neutrality": "neutral",
        "surprised": "surprise",
    }
    return aliases.get(text, text)


def load_test_rows(dataset_root: Path) -> list[dict[str, Any]]:
    image_dir = find_single_path(dataset_root, ["Image-*/Image/original", "Image/original"])
    label_file = find_single_path(
        dataset_root,
        ["EmoLabel-*/EmoLabel/list_patition_label.txt", "EmoLabel/list_patition_label.txt"],
    )
    rows: list[dict[str, Any]] = []
    with label_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            image_name, label_text = line.split()
            if not image_name.startswith("test_"):
                continue
            label = int(label_text)
            rows.append(
                {
                    "image_name": image_name,
                    "label": label,
                    "class_name": LABEL_TO_NAME[label],
                    "image_path": str((image_dir / image_name).resolve()),
                }
            )
    return rows


def limit_rows(rows: list[dict[str, Any]], max_samples: int) -> list[dict[str, Any]]:
    if max_samples <= 0 or max_samples >= len(rows):
        return rows
    return rows[:max_samples]


def choose_box(result) -> DetectionBox | None:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    xyxy = boxes.xyxy.cpu().tolist()
    confs = boxes.conf.cpu().tolist()
    best_item = None
    for coords, conf in zip(xyxy, confs):
        x1, y1, x2, y2 = coords
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        score = float(conf) * area
        candidate = (score, conf, coords)
        if best_item is None or candidate > best_item:
            best_item = candidate
    if best_item is None:
        return None
    _, conf, coords = best_item
    x1, y1, x2, y2 = coords
    return DetectionBox(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), float(conf))


def clamp_and_expand(box: DetectionBox, size: tuple[int, int], margin_ratio: float) -> DetectionBox:
    width, height = size
    x1 = max(0, min(box.x1, width - 1))
    y1 = max(0, min(box.y1, height - 1))
    x2 = max(x1 + 1, min(box.x2, width))
    y2 = max(y1 + 1, min(box.y2, height))
    box_w = x2 - x1
    box_h = y2 - y1
    mx = int(round(box_w * margin_ratio))
    my = int(round(box_h * margin_ratio))
    x1 = max(0, x1 - mx)
    y1 = max(0, y1 - my)
    x2 = min(width, x2 + mx)
    y2 = min(height, y2 + my)
    return DetectionBox(x1, y1, x2, y2, box.score)


def pil_to_numpy(image: Image.Image) -> np.ndarray:
    return np.ascontiguousarray(np.array(image))


def init_torch_model(model, checkpoint_path: Path, device: torch.device, state_key: str = "model_state_dict"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get(state_key, checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return checkpoint


def predict_torch_classifier(
    model,
    transform,
    crops: list[Image.Image],
    batch_size: int,
    device: torch.device,
) -> list[str]:
    predictions: list[str] = []
    with torch.no_grad():
        for start in range(0, len(crops), batch_size):
            batch_crops = crops[start : start + batch_size]
            batch_tensor = torch.stack([transform(crop) for crop in batch_crops]).to(device)
            logits = model(batch_tensor)
            pred_indices = logits.argmax(dim=1).tolist()
            predictions.extend(CANONICAL_CLASS_NAMES[index] for index in pred_indices)
    return predictions


def summarize_scheme(rows: list[dict[str, Any]], scheme_name: str) -> dict[str, Any]:
    total = len(rows)
    valid_rows = [row for row in rows if row.get(f"{scheme_name}_pred")]
    correct = sum(row.get(f"{scheme_name}_correct", False) for row in rows)
    per_class_total = Counter(row["class_name"] for row in rows)
    per_class_correct = Counter(
        row["class_name"] for row in rows if row.get(f"{scheme_name}_correct", False)
    )
    return {
        "scheme": scheme_name,
        "num_samples": total,
        "num_predictions": len(valid_rows),
        "num_missing_predictions": total - len(valid_rows),
        "accuracy": round(correct / total, 6) if total else 0.0,
        "per_class_accuracy": {
            class_name: round(per_class_correct[class_name] / per_class_total[class_name], 6)
            for class_name in CANONICAL_CLASS_NAMES
            if per_class_total[class_name] > 0
        },
    }


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    defaults = locate_default_models(dataset_root)
    detector_model_path = (args.detector_model or defaults["detector_model"]).resolve()
    single_step_model_path = (args.single_step_model or defaults["single_step_model"])
    yolo_original_model_path = (args.yolo_original_model or defaults["yolo_original_model"]).resolve()
    yolo_cropped_model_path = (args.yolo_cropped_model or defaults["yolo_cropped_model"]).resolve()
    efficientface_checkpoint = (args.efficientface_checkpoint or defaults["efficientface_checkpoint"]).resolve()
    mobilenet_checkpoint = (
        (args.mobilenet_checkpoint or defaults["mobilenet_checkpoint"]).resolve()
        if (args.mobilenet_checkpoint or defaults["mobilenet_checkpoint"])
        else None
    )

    device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    rows = limit_rows(load_test_rows(dataset_root), args.max_samples)
    metadata = {
        "dataset_root": str(dataset_root),
        "num_test_samples": len(rows),
        "device": device_name,
        "models": {
            "detector_model": str(detector_model_path),
            "single_step_model": str(single_step_model_path) if single_step_model_path else None,
            "yolo_original_model": str(yolo_original_model_path),
            "yolo_cropped_model": str(yolo_cropped_model_path),
            "efficientface_checkpoint": str(efficientface_checkpoint),
            "mobilenet_checkpoint": str(mobilenet_checkpoint) if mobilenet_checkpoint else None,
        },
    }

    detector = YOLO(str(detector_model_path))
    single_step_model = YOLO(str(single_step_model_path)) if single_step_model_path else None
    yolo_original_model = YOLO(str(yolo_original_model_path))
    yolo_cropped_model = YOLO(str(yolo_cropped_model_path))

    eff_transform = build_eff_transforms(224)[1]
    efficientface_model = build_efficientface_model(num_classes=len(EFF_CLASS_NAMES))
    init_torch_model(efficientface_model, efficientface_checkpoint, device)

    mobilenet_model = None
    mbv3_transform = None
    if mobilenet_checkpoint:
        mobilenet_model = build_mobilenet_model("mobilenet_v3_small", len(MBV3_CLASS_NAMES), pretrained=False)
        init_torch_model(mobilenet_model, mobilenet_checkpoint, device)
        from raf_mobilenetv3.engine import build_transforms as build_mbv3_transforms

        mbv3_transform = build_mbv3_transforms(224)[1]

    timing = defaultdict(float)

    for start in range(0, len(rows), args.batch_size):
        batch_rows = rows[start : start + args.batch_size]
        image_paths = [row["image_path"] for row in batch_rows]
        batch_images = [Image.open(path).convert("RGB") for path in image_paths]

        t0 = time.perf_counter()
        detector_results = detector.predict(
            source=image_paths, device=device_name, imgsz=640, conf=0.25, max_det=20, verbose=False
        )
        timing["detector_seconds"] += time.perf_counter() - t0

        crops_for_classifiers: list[Image.Image] = []
        crop_owner_indices: list[int] = []
        for idx, (row, image, det_result) in enumerate(zip(batch_rows, batch_images, detector_results)):
            det_box = choose_box(det_result)
            if det_box is None:
                row["detector_box"] = None
                continue
            det_box = clamp_and_expand(det_box, image.size, args.crop_margin_ratio)
            row["detector_box"] = [det_box.x1, det_box.y1, det_box.x2, det_box.y2]
            crop = image.crop((det_box.x1, det_box.y1, det_box.x2, det_box.y2))
            crops_for_classifiers.append(crop)
            crop_owner_indices.append(idx)

        if single_step_model is not None:
            t0 = time.perf_counter()
            step_results = single_step_model.predict(
                source=image_paths, device=device_name, imgsz=640, conf=0.25, max_det=20, verbose=False
            )
            timing["single_step_seconds"] += time.perf_counter() - t0
            for row, result in zip(batch_rows, step_results):
                box = choose_box(result)
                if box is None:
                    row["single_step_pred"] = None
                    row["single_step_conf"] = None
                    row["single_step_correct"] = False
                    continue
                best_idx = int(result.boxes.cls.cpu().tolist()[0]) if len(result.boxes) == 1 else None
                if len(result.boxes) > 1:
                    xyxy = result.boxes.xyxy.cpu().tolist()
                    confs = result.boxes.conf.cpu().tolist()
                    clss = result.boxes.cls.cpu().tolist()
                    ranked = []
                    for coords, conf, cls_id in zip(xyxy, confs, clss):
                        area = max(0.0, coords[2] - coords[0]) * max(0.0, coords[3] - coords[1])
                        ranked.append((float(conf) * area, int(cls_id), float(conf)))
                    ranked.sort(reverse=True)
                    _, best_idx, best_conf = ranked[0]
                else:
                    best_conf = float(result.boxes.conf.cpu().tolist()[0])
                pred_name = canonicalize_name(result.names[best_idx])
                row["single_step_pred"] = pred_name
                row["single_step_conf"] = round(best_conf, 6)
                row["single_step_correct"] = pred_name == row["class_name"]

        t0 = time.perf_counter()
        original_results = yolo_original_model.predict(
            source=image_paths, device=device_name, imgsz=640, batch=args.batch_size, verbose=False
        )
        timing["yolo_original_seconds"] += time.perf_counter() - t0
        for row, result in zip(batch_rows, original_results):
            pred_name = canonicalize_name(result.names[int(result.probs.top1)])
            row["yolo_original_pred"] = pred_name
            row["yolo_original_conf"] = round(float(result.probs.top1conf), 6)
            row["yolo_original_correct"] = pred_name == row["class_name"]

        if crops_for_classifiers:
            crop_arrays = [pil_to_numpy(crop.resize((100, 100), Image.BILINEAR)) for crop in crops_for_classifiers]
            t0 = time.perf_counter()
            original_on_crop_results = yolo_original_model.predict(
                source=crop_arrays, device=device_name, imgsz=100, batch=args.batch_size, verbose=False
            )
            timing["yolo_original_on_crop_seconds"] += time.perf_counter() - t0
            for owner_idx, result in zip(crop_owner_indices, original_on_crop_results):
                pred_name = canonicalize_name(result.names[int(result.probs.top1)])
                row = batch_rows[owner_idx]
                row["yolo_original_on_crop_pred"] = pred_name
                row["yolo_original_on_crop_conf"] = round(float(result.probs.top1conf), 6)
                row["yolo_original_on_crop_correct"] = pred_name == row["class_name"]

            t0 = time.perf_counter()
            cropped_results = yolo_cropped_model.predict(
                source=crop_arrays, device=device_name, imgsz=100, batch=args.batch_size, verbose=False
            )
            timing["yolo_cropped_seconds"] += time.perf_counter() - t0
            for owner_idx, result in zip(crop_owner_indices, cropped_results):
                pred_name = canonicalize_name(result.names[int(result.probs.top1)])
                row = batch_rows[owner_idx]
                row["yolo_cropped_pred"] = pred_name
                row["yolo_cropped_conf"] = round(float(result.probs.top1conf), 6)
                row["yolo_cropped_correct"] = pred_name == row["class_name"]

            t0 = time.perf_counter()
            eff_predictions = predict_torch_classifier(
                model=efficientface_model,
                transform=eff_transform,
                crops=crops_for_classifiers,
                batch_size=args.batch_size,
                device=device,
            )
            timing["efficientface_seconds"] += time.perf_counter() - t0
            for owner_idx, pred_name in zip(crop_owner_indices, eff_predictions):
                row = batch_rows[owner_idx]
                row["efficientface_pred"] = pred_name
                row["efficientface_correct"] = pred_name == row["class_name"]

            if mobilenet_model is not None and mbv3_transform is not None:
                t0 = time.perf_counter()
                mbv3_predictions = predict_torch_classifier(
                    model=mobilenet_model,
                    transform=mbv3_transform,
                    crops=crops_for_classifiers,
                    batch_size=args.batch_size,
                    device=device,
                )
                timing["mobilenet_seconds"] += time.perf_counter() - t0
                for owner_idx, pred_name in zip(crop_owner_indices, mbv3_predictions):
                    row = batch_rows[owner_idx]
                    row["mobilenet_pred"] = pred_name
                    row["mobilenet_correct"] = pred_name == row["class_name"]

        for row in batch_rows:
            for scheme in ["yolo_original_on_crop", "yolo_cropped", "efficientface", "mobilenet"]:
                row.setdefault(f"{scheme}_pred", None)
                row.setdefault(f"{scheme}_correct", False)

        for image in batch_images:
            image.close()

        print(f"Processed {min(start + args.batch_size, len(rows))}/{len(rows)}")

    scheme_names = ["single_step", "yolo_original", "yolo_original_on_crop", "yolo_cropped", "efficientface"]
    if mobilenet_model is not None:
        scheme_names.append("mobilenet")

    summary = {
        "metadata": metadata,
        "schemes": {name: summarize_scheme(rows, name) for name in scheme_names},
        "timing_seconds": {key: round(value, 3) for key, value in timing.items()},
    }

    csv_path = output_dir / "comparison_predictions.csv"
    fieldnames = [
        "image_name",
        "label",
        "class_name",
        "detector_box",
        "single_step_pred",
        "single_step_conf",
        "single_step_correct",
        "yolo_original_pred",
        "yolo_original_conf",
        "yolo_original_correct",
        "yolo_original_on_crop_pred",
        "yolo_original_on_crop_conf",
        "yolo_original_on_crop_correct",
        "yolo_cropped_pred",
        "yolo_cropped_conf",
        "yolo_cropped_correct",
        "efficientface_pred",
        "efficientface_correct",
        "mobilenet_pred",
        "mobilenet_correct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})

    json_path = output_dir / "comparison_summary.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
