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
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent  # 整理包: MobileNetV3 源码位于 scripts/RAF-DB/MobileNetV3/src
MBV3_SRC = PROJECT_ROOT / "MobileNetV3" / "src"
if str(MBV3_SRC) not in sys.path:
    sys.path.insert(0, str(MBV3_SRC))
COMMON_DIR = PROJECT_ROOT.parent / "common"
if str(COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(COMMON_DIR))

from rafdb_protocol import load_paths  # noqa: E402

from raf_mobilenetv3.constants import CLASS_NAMES, NAME_TO_INDEX
from raf_mobilenetv3.engine import build_transforms
from raf_mobilenetv3.modeling import build_model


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
    parser = argparse.ArgumentParser(description="Benchmark MobileNetV3 on RAF-DB benchmark cls data.")
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    return parser.parse_args()


def build_alt_eval_transform(image_size: int):
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]
    )


def discover_checkpoints() -> dict[str, Path]:
    # checkpoint 未复制进整理包（已确认损坏），仍从原始工作区 dataset/RAF-DB/MobileNetV3 查找
    mobile_root = load_paths()["rafdb_root"] / "MobileNetV3"
    candidates = sorted((mobile_root).rglob("best.pt"))
    checkpoint_map: dict[str, Path] = {}
    for path in candidates:
        text = str(path)
        if "\\结果\\" in text or "/结果/" in text:
            # 取排序后第一个（结果/checkpoints/best.pt），避免被 结果/latest_training_result_unzipped 下的 debug run 覆盖
            checkpoint_map.setdefault("mobilenetv3_result_best", path)
        elif "debug" not in text.lower():
            checkpoint_map[path.parent.parent.parent.name] = path
    if "mobilenetv3_result_best" not in checkpoint_map and candidates:
        checkpoint_map["mobilenetv3_result_best"] = candidates[-1]
    return checkpoint_map


def load_checkpoint(model, checkpoint_path: Path, device) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return checkpoint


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

    image_size = 224
    checkpoint_map = discover_checkpoints()
    if not checkpoint_map:
        raise FileNotFoundError("No MobileNetV3 checkpoints found.")

    transform_map = {
        "center_crop": build_transforms(image_size)[1],
        "direct_resize": build_alt_eval_transform(image_size),
    }

    all_runs: list[dict] = []
    best_run = None
    for checkpoint_name, checkpoint_path in checkpoint_map.items():
        for transform_name, transform in transform_map.items():
            dataset = BenchmarkClassDataset(dataset_root, transform)
            loader = DataLoader(
                dataset,
                batch_size=args.batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=device.type == "cuda",
            )
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            config = checkpoint.get("config", {})
            architecture = str(config.get("architecture", "mobilenet_v3_small"))
            model = build_model(architecture, len(CLASS_NAMES), pretrained=False)
            load_checkpoint(model, checkpoint_path, device)
            for tta_flip in [False, True]:
                metrics, rows = evaluate(model, loader, device, tta_flip)
                run_name = f"{checkpoint_name}__{transform_name}__tta_{'flip' if tta_flip else 'off'}"
                csv_path = output_dir / f"{run_name}.csv"
                with csv_path.open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(
                        handle,
                        fieldnames=["image_name", "target", "prediction", "confidence", "correct"],
                    )
                    writer.writeheader()
                    writer.writerows(rows)
                run_info = {
                    "run_name": run_name,
                    "checkpoint": str(checkpoint_path.resolve()),
                    "architecture": architecture,
                    "transform": transform_name,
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
