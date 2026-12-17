from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

CLASS_NAMES = [
    "surprise",
    "fear",
    "disgust",
    "happiness",
    "sadness",
    "anger",
    "neutral",
]

LABEL_TO_NAME = {index + 1: name for index, name in enumerate(CLASS_NAMES)}


def find_single_path(root: Path, patterns: list[str]) -> Path:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(root.glob(pattern))
    unique_matches = sorted({path.resolve() for path in matches})
    if len(unique_matches) != 1:
        raise FileNotFoundError(f"Expected exactly one match for {patterns}, found {unique_matches}")
    return unique_matches[0]


def resolve_dataset_paths(dataset_root: Path) -> dict[str, Path]:
    return {
        "image_dir": find_single_path(dataset_root, ["Image-*/Image/original", "Image/original"]),
        "bbox_dir": find_single_path(
            dataset_root, ["Annotation-*/Annotation/boundingbox", "Annotation/boundingbox"]
        ),
        "label_file": find_single_path(
            dataset_root, ["EmoLabel-*/EmoLabel/list_patition_label.txt", "EmoLabel/list_patition_label.txt"]
        ),
    }


def load_labels(label_file: Path) -> list[dict]:
    rows: list[dict] = []
    with label_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            image_name, label_text = line.split()
            label = int(label_text)
            rows.append(
                {
                    "image_name": image_name,
                    "label": label,
                    "class_name": LABEL_TO_NAME[label],
                    "split": "train" if image_name.startswith("train_") else "test",
                }
            )
    return rows


def split_train_val(rows: list[dict], val_ratio: float, seed: int) -> list[dict]:
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if row["split"] == "train":
            grouped[row["label"]].append(row)

    rng = random.Random(seed)
    val_names: set[str] = set()
    for items in grouped.values():
        items = list(items)
        rng.shuffle(items)
        val_count = max(1, round(len(items) * val_ratio))
        for item in items[:val_count]:
            val_names.add(item["image_name"])

    updated_rows: list[dict] = []
    for row in rows:
        new_row = dict(row)
        if row["split"] == "train" and row["image_name"] in val_names:
            new_row["split"] = "val"
        updated_rows.append(new_row)
    return updated_rows


def read_bbox_xyxy(bbox_path: Path, image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    values = [float(value) for value in bbox_path.read_text(encoding="utf-8").split()]
    if len(values) != 4:
        raise ValueError(f"Unexpected bbox format: {bbox_path}")
    width, height = image_size
    x1, y1, x2, y2 = values
    x1 = max(0, min(int(round(x1)), width - 1))
    y1 = max(0, min(int(round(y1)), height - 1))
    x2 = max(x1 + 1, min(int(round(x2)), width))
    y2 = max(y1 + 1, min(int(round(y2)), height))
    return x1, y1, x2, y2


def expand_box(
    box: tuple[int, int, int, int], image_size: tuple[int, int], margin_ratio: float
) -> tuple[int, int, int, int]:
    width, height = image_size
    x1, y1, x2, y2 = box
    box_w = x2 - x1
    box_h = y2 - y1
    margin_x = int(round(box_w * margin_ratio))
    margin_y = int(round(box_h * margin_ratio))
    x1 = max(0, x1 - margin_x)
    y1 = max(0, y1 - margin_y)
    x2 = min(width, x2 + margin_x)
    y2 = min(height, y2 + margin_y)
    return x1, y1, x2, y2


def crop_and_save(
    image_path: Path,
    bbox_path: Path,
    output_path: Path,
    image_size: int,
    margin_ratio: float,
) -> tuple[int, int, int, int]:
    with Image.open(image_path).convert("RGB") as image:
        box = expand_box(read_bbox_xyxy(bbox_path, image.size), image.size, margin_ratio)
        face = image.crop(box).resize((image_size, image_size), Image.BILINEAR)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        face.save(output_path, quality=95)
    return box


def summarize(rows: list[dict]) -> dict[str, dict[str, int]]:
    summary: dict[str, dict[str, int]] = {}
    for split in ["train", "val", "test"]:
        counter = Counter(row["class_name"] for row in rows if row["split"] == split)
        summary[split] = dict(counter)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RAF-DB cropped-face dataset for YOLOv8 classification.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=100)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--margin-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    paths = resolve_dataset_paths(dataset_root)
    rows = split_train_val(load_labels(paths["label_file"]), val_ratio=args.val_ratio, seed=args.seed)

    manifest_rows: list[dict] = []
    for index, row in enumerate(rows, start=1):
        image_path = paths["image_dir"] / row["image_name"]
        bbox_path = paths["bbox_dir"] / row["image_name"].replace(".jpg", "_boundingbox.txt")
        output_path = output_dir / row["split"] / row["class_name"] / row["image_name"]
        box = crop_and_save(
            image_path=image_path,
            bbox_path=bbox_path,
            output_path=output_path,
            image_size=args.image_size,
            margin_ratio=args.margin_ratio,
        )
        manifest_rows.append(
            {
                **row,
                "source_image": str(image_path),
                "crop_image": str(output_path),
                "bbox_x1": box[0],
                "bbox_y1": box[1],
                "bbox_x2": box[2],
                "bbox_y2": box[3],
            }
        )
        if index % 1000 == 0:
            print(f"Prepared {index}/{len(rows)} images")

    manifest_path = output_dir / "manifest.jsonl"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = summarize(manifest_rows)
    summary["num_images"] = len(manifest_rows)
    summary["image_size"] = args.image_size
    summary["margin_ratio"] = args.margin_ratio
    summary["dataset_root"] = str(dataset_root)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output_dir / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
