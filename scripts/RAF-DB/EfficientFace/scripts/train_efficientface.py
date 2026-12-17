from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from raf_efficientface.config import load_json_config
from raf_efficientface.constants import CLASS_NAMES, NUM_CLASSES
from raf_efficientface.engine import (
    compute_class_weights,
    create_datasets,
    evaluate,
    save_checkpoint,
    save_history,
    set_seed,
    train_one_epoch,
)
from raf_efficientface.modeling import build_model, load_pretrained_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EfficientFace on RAF-DB.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--device", default="")
    parser.add_argument("--checkpoint", type=Path, default=None)
    return parser.parse_args()


def build_optimizer(model, config: dict):
    optimizer_name = str(config.get("optimizer", "adamw")).lower()
    lr = float(config["learning_rate"])
    weight_decay = float(config["weight_decay"])
    if optimizer_name == "adamw":
        return AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if optimizer_name == "sgd":
        return SGD(
            model.parameters(),
            lr=lr,
            momentum=float(config.get("momentum", 0.9)),
            weight_decay=weight_decay,
            nesterov=True,
        )
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def load_training_checkpoint(
    model,
    checkpoint_path: Path,
    device,
    optimizer=None,
    scheduler=None,
    scaler=None,
) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    resumed_state = False
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        resumed_state = True
    if scheduler is not None and checkpoint.get("scheduler_state_dict") is not None:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        resumed_state = True
    if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        resumed_state = True

    return {
        "checkpoint_epoch": int(checkpoint.get("epoch", 0)),
        "history": checkpoint.get("history", []),
        "best_val_accuracy": float(checkpoint.get("val_accuracy", -1.0)),
        "resumed_state": resumed_state,
    }


def main() -> None:
    args = parse_args()
    config = load_json_config(args.config)
    if args.epochs > 0:
        config["epochs"] = args.epochs
    if args.batch_size > 0:
        config["batch_size"] = args.batch_size
    if args.device:
        config["device"] = args.device
    if args.checkpoint is not None:
        config["init_checkpoint"] = str(args.checkpoint.resolve())

    prepared_data_dir = Path(config["prepared_data_dir"]).resolve()
    if not prepared_data_dir.exists():
        raise FileNotFoundError(f"Prepared data directory not found: {prepared_data_dir}")

    run_name = f"{config['run_name']}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = Path(config["project_root"]).resolve() / "runs" / run_name
    checkpoints_dir = run_dir / "checkpoints"
    history_path = run_dir / "history.json"
    config_snapshot = run_dir / "config.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    config_snapshot.write_text(json.dumps(config, indent=2), encoding="utf-8")

    set_seed(int(config["seed"]))
    device_name = config["device"]
    if device_name == "cuda" and not torch.cuda.is_available():
        device_name = "cpu"
    device = torch.device(device_name)
    amp_enabled = bool(config["amp"]) and device.type == "cuda"
    channels_last = bool(config.get("channels_last", False)) and device.type == "cuda"

    train_ds, val_ds, test_ds = create_datasets(prepared_data_dir, int(config["image_size"]))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(config["num_workers"]) > 0,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(config["num_workers"]) > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
        persistent_workers=int(config["num_workers"]) > 0,
    )

    model = build_model(num_classes=NUM_CLASSES).to(device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)

    pretrained_info = {}
    checkpoint_path = str(config.get("pretrained_checkpoint", "")).strip()
    if checkpoint_path:
        pretrained_info = load_pretrained_checkpoint(model, Path(checkpoint_path), device=device)
        print({"pretrained_checkpoint": checkpoint_path, **pretrained_info})

    class_weights = None
    if bool(config["use_class_weights"]):
        class_weights = compute_class_weights(train_ds).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=float(config["label_smoothing"]),
    )
    optimizer = build_optimizer(model, config)
    scheduler_name = str(config.get("scheduler", "cosine")).lower()
    scheduler = None
    if scheduler_name == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(config["epochs"])),
            eta_min=float(config.get("min_lr", 0.0)),
        )
    elif scheduler_name != "none":
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)

    history: list[dict] = []
    best_val_acc = -1.0
    best_epoch = -1
    patience = 0
    start_epoch = 0

    init_checkpoint = str(config.get("init_checkpoint", "")).strip()
    if init_checkpoint:
        checkpoint_info = load_training_checkpoint(
            model=model,
            checkpoint_path=Path(init_checkpoint),
            device=device,
            optimizer=optimizer if bool(config.get("resume_optimizer_state", False)) else None,
            scheduler=scheduler if bool(config.get("resume_optimizer_state", False)) else None,
            scaler=scaler if bool(config.get("resume_optimizer_state", False)) else None,
        )
        print({"init_checkpoint": init_checkpoint, **checkpoint_info})
        if checkpoint_info["resumed_state"]:
            start_epoch = checkpoint_info["checkpoint_epoch"]
            history = checkpoint_info["history"] if isinstance(checkpoint_info["history"], list) else []
            best_val_acc = checkpoint_info["best_val_accuracy"]
            best_epoch = checkpoint_info["checkpoint_epoch"]

    for epoch in range(start_epoch + 1, int(config["epochs"]) + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            grad_clip_norm=float(config.get("grad_clip_norm", 0.0)),
            channels_last=channels_last,
        )
        val_metrics = evaluate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
            channels_last=channels_last,
        )
        if scheduler is not None:
            scheduler.step()

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "val_loss": round(val_metrics["loss"], 6),
            "val_accuracy": round(val_metrics["accuracy"], 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
        }
        history.append(epoch_record)
        save_history(history_path, history)
        print(epoch_record)

        checkpoint_payload = {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "scaler_state_dict": scaler.state_dict(),
            "config": config,
            "epoch": epoch,
            "classes": CLASS_NAMES,
            "val_accuracy": val_metrics["accuracy"],
            "pretrained_info": pretrained_info,
            "history": history,
        }
        if epoch % int(config["save_every"]) == 0:
            save_checkpoint(checkpoints_dir / f"epoch_{epoch:03d}.pt", checkpoint_payload)
        save_checkpoint(checkpoints_dir / "last.pt", checkpoint_payload)

        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
            patience = 0
            save_checkpoint(checkpoints_dir / "best.pt", checkpoint_payload)
        else:
            patience += 1

        if patience >= int(config["early_stop_patience"]):
            print(f"Early stopping at epoch {epoch}")
            break

    best_checkpoint = torch.load(checkpoints_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_checkpoint["model_state_dict"])
    test_metrics = evaluate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        amp_enabled=False,
        channels_last=channels_last,
    )
    report = {
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_val_acc, 6),
        "test_accuracy": round(test_metrics["accuracy"], 6),
        "test_loss": round(test_metrics["loss"], 6),
        "test_per_class_accuracy": {
            CLASS_NAMES[index]: round(value, 6)
            for index, value in sorted(test_metrics["per_class_accuracy"].items())
        },
    }
    (run_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
