from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from raf_efficientface.data import (
    crop_and_save,
    load_labels,
    resolve_dataset_paths,
    save_manifest,
    split_train_val,
    summarize_splits,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RAF-DB face crops for EfficientFace training.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--margin-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = resolve_dataset_paths(args.dataset_root.resolve())
    label_rows = load_labels(paths["label_file"])
    label_rows = split_train_val(label_rows, val_ratio=args.val_ratio, seed=args.seed)
    if args.limit > 0:
        rng = random.Random(args.seed)
        label_rows = rng.sample(label_rows, min(args.limit, len(label_rows)))

    manifest_rows = []
    for index, row in enumerate(label_rows, start=1):
        image_path = paths["image_dir"] / row["image_name"]
        bbox_path = paths["bbox_dir"] / row["image_name"].replace(".jpg", "_boundingbox.txt")
        output_path = args.output_dir / row["split"] / row["class_name"] / row["image_name"]
        box = crop_and_save(
            image_path=image_path,
            bbox_path=bbox_path,
            output_path=output_path,
            margin_ratio=args.margin_ratio,
            image_size=args.image_size,
        )
        manifest_rows.append(
            {
                **row,
                "image_path": str(image_path.resolve()),
                "crop_path": str(output_path.resolve()),
                "bbox_x1": box[0],
                "bbox_y1": box[1],
                "bbox_x2": box[2],
                "bbox_y2": box[3],
            }
        )
        if index % 1000 == 0:
            print(f"Prepared {index}/{len(label_rows)} images")

    save_manifest(manifest_rows, args.output_dir / "manifest.csv")
    summary = {split: dict(counter) for split, counter in summarize_splits(manifest_rows).items()}
    summary["num_images"] = len(manifest_rows)
    summary["image_size"] = args.image_size
    summary["margin_ratio"] = args.margin_ratio
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
