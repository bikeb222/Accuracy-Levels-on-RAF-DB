from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent  # 整理包: EfficientFace 位于 scripts/RAF-DB/EfficientFace
EFF_SRC = PROJECT_ROOT / "EfficientFace" / "src"
if str(EFF_SRC) not in sys.path:
    sys.path.insert(0, str(EFF_SRC))

from raf_efficientface.constants import CLASS_NAMES, NAME_TO_INDEX
from raf_efficientface.data import build_transforms
from raf_efficientface.modeling import build_model


class BenchmarkClassDataset(Dataset):
    def __init__(self, root: Path, transform):
        self.root = root.resolve()
        self.transform = transform
        self.samples: list[tuple[Path, int]] = []
        for class_name in CLASS_NAMES:
            class_dir = self.root / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Missing class directory: {class_dir}")
            for image_path in sorted(class_dir.glob("*.jpg")):
                self.samples.append((image_path, NAME_TO_INDEX[class_name]))
        if not self.samples:
            raise ValueError(f"No jpg samples found under {self.root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        image_tensor = self.transform(image)
        image.close()
        return image_tensor, label, image_path.name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark EfficientFace on RAF-DB benchmark cls data.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="单个 EfficientFace checkpoint；不传时使用原始工作区 EfficientFace/runs 下的两个 best.pt",
    )
    return parser.parse_args()


def load_checkpoint(model, checkpoint_path: Path, device) -> None:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()


@torch.no_grad()
def evaluate(model, loader, device, tta_flip: bool) -> tuple[dict, list[dict]]:
    total = 0
    correct = 0
    per_class_correct = Counter()
    per_class_total = Counter()
    rows: list[dict] = []

    for images, targets, names in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        if tta_flip:
            flipped = torch.flip(images, dims=[3])
            logits = (logits + model(flipped)) / 2.0
        probs = torch.softmax(logits, dim=1)
        pred_indices = probs.argmax(dim=1)
        confs = probs.max(dim=1).values

        total += targets.size(0)
        correct += (pred_indices == targets).sum().item()
        for target, pred, conf, name in zip(targets.tolist(), pred_indices.tolist(), confs.tolist(), names):
            per_class_total[target] += 1
            if target == pred:
                per_class_correct[target] += 1
            rows.append(
                {
                    "image_name": name,
                    "target": CLASS_NAMES[target],
                    "prediction": CLASS_NAMES[pred],
                    "confidence": round(float(conf), 6),
                    "correct": target == pred,
                }
            )

    metrics = {
        "num_images": total,
        "accuracy": round(correct / total, 6),
        "per_class_accuracy": {
            CLASS_NAMES[index]: round(per_class_correct[index] / per_class_total[index], 6)
            for index in range(len(CLASS_NAMES))
        },
    }
    return metrics, rows


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    device_name = args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)

    eval_transform = build_transforms(224)[1]
    dataset = BenchmarkClassDataset(dataset_root, eval_transform)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")

    if args.checkpoint is not None:
        # 整理包用法: --checkpoint models/RAF-DB/rafdb_efficientface_continue30_best_acc0.714472.pt
        checkpoint_map = {args.checkpoint.stem: args.checkpoint.resolve()}
    else:
        checkpoint_map = _default_checkpoint_map()
    _run(checkpoint_map, loader, device, device_name, dataset_root, output_dir)


def _default_checkpoint_map() -> dict:
    # 整理包内副本（与原始 EfficientFace/runs/<run>/checkpoints/best.pt MD5 一致）
    models_dir = PROJECT_ROOT.parents[1] / "models" / "RAF-DB"
    return {
        "efficientface_continue30_20260409_094223": models_dir / "rafdb_efficientface_continue30_best_acc0.714472.pt",
        "efficientface_local_20260409_004954": models_dir / "rafdb_efficientface_local_best_acc0.690678.pt",
    }


def _run(checkpoint_map: dict, loader, device, device_name: str, dataset_root: Path, output_dir: Path) -> None:
    all_runs: list[dict] = []
    best_run = None
    for checkpoint_name, checkpoint_path in checkpoint_map.items():
        model = build_model(num_classes=len(CLASS_NAMES))
        load_checkpoint(model, checkpoint_path, device)
        for tta_flip in [False, True]:
            metrics, rows = evaluate(model, loader, device, tta_flip)
            run_name = f"{checkpoint_name}__tta_{'flip' if tta_flip else 'off'}"
            csv_path = output_dir / f"{run_name}.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image_name", "target", "prediction", "confidence", "correct"])
                writer.writeheader()
                writer.writerows(rows)
            run_info = {
                "run_name": run_name,
                "checkpoint": str(checkpoint_path.resolve()),
                "tta_flip": tta_flip,
                **metrics,
                "predictions_csv": str(csv_path),
            }
            all_runs.append(run_info)
            if best_run is None or run_info["accuracy"] > best_run["accuracy"]:
                best_run = run_info
            print(json.dumps(run_info, ensure_ascii=False))

    summary = {
        "dataset_root": str(dataset_root),
        "device": device_name,
        "runs": all_runs,
        "best": best_run,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
