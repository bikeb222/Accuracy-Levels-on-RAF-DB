from __future__ import annotations

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from torchvision import transforms

from .constants import LABEL_TO_NAME, RAF_MEAN, RAF_STD


def _find_single_path(root: Path, patterns: list[str]) -> Path:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(root.glob(pattern))
    unique_matches = sorted({path.resolve() for path in matches})
    if len(unique_matches) != 1:
        raise FileNotFoundError(f"Expected exactly one match for {patterns}, found {unique_matches}")
    return unique_matches[0]


def resolve_dataset_paths(dataset_root: Path) -> dict[str, Path]:
    image_dir = _find_single_path(
        dataset_root,
        ["Image-*/Image/original", "Image/original"],
    )
    bbox_dir = _find_single_path(
        dataset_root,
        ["Annotation-*/Annotation/boundingbox", "Annotation/boundingbox"],
    )
    label_file = _find_single_path(
        dataset_root,
        ["EmoLabel-*/EmoLabel/list_patition_label.txt", "EmoLabel/list_patition_label.txt"],
    )
    return {
        "image_dir": image_dir,
        "bbox_dir": bbox_dir,
        "label_file": label_file,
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
    margin_ratio: float,
    image_size: int,
) -> tuple[int, int, int, int]:
    image = Image.open(image_path).convert("RGB")
    box = read_bbox_xyxy(bbox_path, image.size)
    box = expand_box(box, image.size, margin_ratio)
    face = image.crop(box).resize((image_size, image_size), Image.BILINEAR)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    face.save(output_path, quality=95)
    image.close()
    return box


def save_manifest(rows: list[dict], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize_splits(rows: list[dict]) -> dict[str, Counter]:
    summary: dict[str, Counter] = {}
    for split in ["train", "val", "test"]:
        summary[split] = Counter(row["class_name"] for row in rows if row["split"] == split)
    return summary


def build_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop((image_size, image_size), scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(RAF_MEAN, RAF_STD),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(RAF_MEAN, RAF_STD),
        ]
    )
    return train_transform, eval_transform
