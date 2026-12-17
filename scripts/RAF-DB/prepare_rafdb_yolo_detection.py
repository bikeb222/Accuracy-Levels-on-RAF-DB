from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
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
    parser = argparse.ArgumentParser(description="Prepare RAF-DB YOLO detection datasets from official or WiderFace boxes.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--widerface-model", type=Path, required=True)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-det", type=int, default=20)
    return parser.parse_args()


def find_single_path(root: Path, patterns: list[str]) -> Path:
    matches: list[Path] = []
    for pattern in patterns:
        matches.extend(root.glob(pattern))
    unique = sorted({path.resolve() for path in matches})
    if len(unique) != 1:
        raise FileNotFoundError(f"Expected exactly one match for {patterns}, found {unique}")
    return unique[0]


def load_rows(dataset_root: Path) -> list[dict]:
    image_dir = find_single_path(dataset_root, ["Image-*/Image/original", "Image/original"])
    bbox_dir = find_single_path(dataset_root, ["Annotation-*/Annotation/boundingbox", "Annotation/boundingbox"])
    label_file = find_single_path(
        dataset_root,
        ["EmoLabel-*/EmoLabel/list_patition_label.txt", "EmoLabel/list_patition_label.txt"],
    )
    rows: list[dict] = []
    with label_file.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            image_name, label_text = line.split()
            split = "test" if image_name.startswith("test_") else "train"
            stem = Path(image_name).stem
            bbox_name = f"{stem}_boundingbox.txt"
            rows.append(
                {
                    "image_name": image_name,
                    "image_path": (image_dir / image_name).resolve(),
                    "bbox_path": (bbox_dir / bbox_name).resolve(),
                    "class_id": int(label_text) - 1,
                    "class_name": CLASS_NAMES[int(label_text) - 1],
                    "split": split,
                }
            )
    return rows


def split_train_val(rows: list[dict], val_ratio: float, seed: int) -> None:
    train_rows = [row for row in rows if row["split"] == "train"]
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in train_rows:
        grouped[row["class_id"]].append(row)

    rng = random.Random(seed)
    val_names: set[str] = set()
    for class_rows in grouped.values():
        class_rows = class_rows[:]
        rng.shuffle(class_rows)
        val_count = max(1, int(round(len(class_rows) * val_ratio)))
        for row in class_rows[:val_count]:
            val_names.add(row["image_name"])

    for row in train_rows:
        row["split"] = "val" if row["image_name"] in val_names else "train"


def load_official_box(path: Path) -> tuple[float, float, float, float]:
    values = [float(item) for item in path.read_text(encoding="utf-8").strip().split()]
    if len(values) != 4:
        raise ValueError(f"Unexpected bbox format in {path}: {values}")
    x1, y1, x2, y2 = values
    return x1, y1, x2, y2


def clamp_box(box: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    x1 = min(max(x1, 0.0), width - 1.0)
    y1 = min(max(y1, 0.0), height - 1.0)
    x2 = min(max(x2, x1 + 1.0), float(width))
    y2 = min(max(y2, y1 + 1.0), float(height))
    return x1, y1, x2, y2


def xyxy_to_yolo(box: tuple[float, float, float, float], width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = clamp_box(box, width, height)
    box_w = x2 - x1
    box_h = y2 - y1
    center_x = x1 + box_w / 2.0
    center_y = y1 + box_h / 2.0
    return center_x / width, center_y / height, box_w / width, box_h / height


def choose_detection_box(result) -> tuple[float, float, float, float] | None:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return None
    best = None
    for coords, conf in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
        x1, y1, x2, y2 = coords
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        score = float(conf) * area
        candidate = (score, (x1, y1, x2, y2))
        if best is None or candidate > best:
            best = candidate
    if best is None:
        return None
    return best[1]


def ensure_dirs(dataset_dir: Path) -> None:
    for split in ["train", "val", "test"]:
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_split_lists(dataset_dir: Path, rows: list[dict]) -> None:
    for split in ["train", "val", "test"]:
        lines = [str(row["image_path"]) for row in rows if row["split"] == split]
        (dataset_dir / f"{split}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def write_yaml(dataset_dir: Path) -> None:
    content = "\n".join(
        [
            f"path: {dataset_dir.as_posix()}",
            "train: train.txt",
            "val: val.txt",
            "test: test.txt",
            "",
            f"nc: {len(CLASS_NAMES)}",
            "names:",
        ]
        + [f"  {idx}: {name}" for idx, name in enumerate(CLASS_NAMES)]
        + [""]
    )
    (dataset_dir / "dataset.yaml").write_text(content, encoding="utf-8")


def write_summary(dataset_dir: Path, rows: list[dict], source_name: str, missing: int = 0) -> None:
    split_counts = Counter(row["split"] for row in rows)
    class_counts: dict[str, dict[str, int]] = {}
    for split in ["train", "val", "test"]:
        counter = Counter(row["class_name"] for row in rows if row["split"] == split)
        class_counts[split] = {name: counter.get(name, 0) for name in CLASS_NAMES}
    summary = {
        "dataset_dir": str(dataset_dir),
        "box_source": source_name,
        "num_images": len(rows),
        "split_counts": dict(split_counts),
        "class_counts": class_counts,
        "num_missing_boxes": missing,
    }
    (dataset_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def build_official_dataset(rows: list[dict], dataset_dir: Path) -> None:
    ensure_dirs(dataset_dir)
    for row in rows:
        with Image.open(row["image_path"]) as image:
            width, height = image.size
        yolo_box = xyxy_to_yolo(load_official_box(row["bbox_path"]), width, height)
        label_path = dataset_dir / "labels" / row["split"] / f"{Path(row['image_name']).stem}.txt"
        label_path.write_text(
            f"{row['class_id']} {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}\n",
            encoding="utf-8",
        )
    write_split_lists(dataset_dir, rows)
    write_yaml(dataset_dir)
    write_summary(dataset_dir, rows, "official_bbox", missing=0)


def build_widerface_dataset(
    rows: list[dict],
    dataset_dir: Path,
    widerface_model_path: Path,
    batch_size: int,
    imgsz: int,
    conf: float,
    max_det: int,
    device: str,
) -> None:
    ensure_dirs(dataset_dir)
    model = YOLO(str(widerface_model_path.resolve()))
    missing = 0
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start : start + batch_size]
        image_paths = [str(row["image_path"]) for row in batch_rows]
        results = model.predict(
            source=image_paths,
            device=device,
            imgsz=imgsz,
            conf=conf,
            max_det=max_det,
            verbose=False,
        )
        for row, result in zip(batch_rows, results):
            with Image.open(row["image_path"]) as image:
                width, height = image.size
            detected_box = choose_detection_box(result)
            label_path = dataset_dir / "labels" / row["split"] / f"{Path(row['image_name']).stem}.txt"
            if detected_box is None:
                label_path.write_text("", encoding="utf-8")
                missing += 1
                continue
            yolo_box = xyxy_to_yolo(detected_box, width, height)
            label_path.write_text(
                f"{row['class_id']} {yolo_box[0]:.6f} {yolo_box[1]:.6f} {yolo_box[2]:.6f} {yolo_box[3]:.6f}\n",
                encoding="utf-8",
            )
        print(f"WiderFace labels: {min(start + batch_size, len(rows))}/{len(rows)}")
    write_split_lists(dataset_dir, rows)
    write_yaml(dataset_dir)
    write_summary(dataset_dir, rows, "widerface_detector_bbox", missing=missing)


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    rows = load_rows(dataset_root)
    split_train_val(rows, args.val_ratio, args.seed)

    official_dir = output_root / "rafdb_yolo_official_bbox"
    widerface_dir = output_root / "rafdb_yolo_widerface_bbox"

    build_official_dataset(rows, official_dir)
    build_widerface_dataset(
        rows=rows,
        dataset_dir=widerface_dir,
        widerface_model_path=args.widerface_model,
        batch_size=args.batch_size,
        imgsz=args.imgsz,
        conf=args.conf,
        max_det=args.max_det,
        device=args.device,
    )

    print(f"Official dataset written to: {official_dir}")
    print(f"WiderFace dataset written to: {widerface_dir}")


if __name__ == "__main__":
    main()
