# EfficientFace Workspace

This folder is the local EfficientFace training workspace for RAF-DB expression recognition.

## What Is Included

- Official RAF-DB face-box cropping pipeline.
- EfficientFace model implemented in PyTorch.
- Local training scripts for Windows + Miniconda + PyTorch.
- A debug config for smoke testing and a full config for normal training.

## Folder Layout

- `prepare_data.ps1`
  - Prepare the full cropped-face dataset under `data/processed/`.
- `train_local.ps1`
  - Start full EfficientFace training with the local config.
- `configs/train_local.json`
  - Full local training config.
- `configs/train_local_debug.json`
  - Small debug config for quick smoke tests.
- `scripts/prepare_rafdb.py`
  - Build cropped RAF-DB images and `manifest.csv`.
- `scripts/train_efficientface.py`
  - Train EfficientFace on RAF-DB.
- `src/raf_efficientface/`
  - Reusable model, data, and engine code.

## Recommended Commands

Prepare the full dataset:

```powershell
& "python" `
  ".\scripts\RAF-DB\EfficientFace\scripts\prepare_rafdb.py" `
  --dataset-root ".\dataset\RAF-DB" `
  --output-dir ".\scripts\RAF-DB\EfficientFace\data\processed\rafdb_official_crop_margin15_224" `
  --image-size 224 `
  --val-ratio 0.1 `
  --margin-ratio 0.15 `
  --seed 42
```

Prepare a small debug dataset:

```powershell
& "python" `
  ".\scripts\RAF-DB\EfficientFace\scripts\prepare_rafdb.py" `
  --dataset-root ".\dataset\RAF-DB" `
  --output-dir ".\scripts\RAF-DB\EfficientFace\data\processed\rafdb_official_crop_margin15_224_sample128" `
  --image-size 224 `
  --val-ratio 0.1 `
  --margin-ratio 0.15 `
  --seed 42 `
  --limit 128
```

Run the debug smoke test:

```powershell
& "python" `
  ".\scripts\RAF-DB\EfficientFace\scripts\train_efficientface.py" `
  --config ".\scripts\RAF-DB\EfficientFace\configs\train_local_debug.json"
```

Run full training:

```powershell
& "python" `
  ".\scripts\RAF-DB\EfficientFace\scripts\train_efficientface.py" `
  --config ".\scripts\RAF-DB\EfficientFace\configs\train_local.json"
```

## Notes

- The current setup trains from scratch by default.
- If you later download an EfficientFace checkpoint, set `pretrained_checkpoint` in the config.
- The debug config is intended only to confirm the full pipeline runs end to end.
