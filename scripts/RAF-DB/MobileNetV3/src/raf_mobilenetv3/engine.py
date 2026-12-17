from __future__ import annotations

import csv
import json
import random
from collections import Counter
from pathlib import Path

import torch
from torch import nn
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .constants import CLASS_NAMES, NAME_TO_INDEX


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int) -> tuple[transforms.Compose, transforms.Compose]:
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(int(image_size * 1.14)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ]
    )
    return train_transform, eval_transform


class ManifestImageDataset(Dataset):
    def __init__(self, manifest_path: Path, split: str, transform):
        self.transform = transform
        self.classes = list(CLASS_NAMES)
        self.class_to_idx = dict(NAME_TO_INDEX)
        self.samples: list[tuple[str, int]] = []

        with manifest_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                if row["split"] != split:
                    continue
                label_index = self.class_to_idx[row["class_name"]]
                self.samples.append((row["crop_path"], label_index))

        if not self.samples:
            raise ValueError(f"No samples found for split '{split}' in {manifest_path}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        image_path, label = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def create_datasets(prepared_data_dir: Path, image_size: int):
    train_transform, eval_transform = build_transforms(image_size)
    manifest_path = prepared_data_dir / "manifest.csv"
    train_ds = ManifestImageDataset(manifest_path, split="train", transform=train_transform)
    val_ds = ManifestImageDataset(manifest_path, split="val", transform=eval_transform)
    test_ds = ManifestImageDataset(manifest_path, split="test", transform=eval_transform)
    return train_ds, val_ds, test_ds


def compute_class_weights(dataset) -> torch.Tensor:
    counts = Counter(label for _, label in dataset.samples)
    total = sum(counts.values())
    weights = []
    for class_index in range(len(dataset.classes)):
        class_count = counts[class_index]
        if class_count == 0:
            weights.append(0.0)
        else:
            weights.append(total / (len(dataset.classes) * class_count))
    return torch.tensor(weights, dtype=torch.float32)


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    predictions = logits.argmax(dim=1)
    correct = (predictions == targets).sum().item()
    return correct / max(1, targets.size(0))


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    scaler,
    device,
    amp_enabled: bool,
):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_items = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * targets.size(0)
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_items += targets.size(0)

    return total_loss / max(1, total_items), total_correct / max(1, total_items)


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp_enabled: bool):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_items = 0
    per_class_correct = Counter()
    per_class_total = Counter()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        predictions = logits.argmax(dim=1)
        total_loss += loss.item() * targets.size(0)
        total_correct += (predictions == targets).sum().item()
        total_items += targets.size(0)

        for target, prediction in zip(targets.tolist(), predictions.tolist()):
            per_class_total[target] += 1
            if target == prediction:
                per_class_correct[target] += 1

    per_class_accuracy = {}
    for class_index, count in per_class_total.items():
        per_class_accuracy[class_index] = per_class_correct[class_index] / max(1, count)

    return {
        "loss": total_loss / max(1, total_items),
        "accuracy": total_correct / max(1, total_items),
        "per_class_accuracy": per_class_accuracy,
    }


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def save_history(path: Path, history: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(history, indent=2), encoding="utf-8")
