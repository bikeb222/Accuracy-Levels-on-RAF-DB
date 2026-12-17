# single_yolov8

> **整理包说明**：本目录复制自 `dataset/RAF-DB/yolov8n_cls_original/`，是主线模型 `rafdb_yolov8n_cls_original_best_acc0.869948.pt` 的云端（L4）训练脚本。
> - 包内改动：`train_l4_yolov8n_cls.sh` 必须显式设置 `DATASET_ROOT`；prepare 脚本改为调用上一级的 `scripts/RAF-DB/prepare_rafdb_original_cls.py`。
> - 下文写的 `image size during training: 224` 已过时，脚本和实际训练参数（`configs/RAF-DB/rafdb_yolov8n_cls_original_args.yaml`）都是 `imgsz=640`。
> - 下文的 `scripts/prepare_rafdb_original_cls.py`、`single_yolov8/...` 等路径是原始工作区的布局。

This workspace is for cloud training on an NVIDIA L4 using RAF-DB original images with `yolov8n-cls`.

## What This Uses

- task: image classification
- model: `yolov8n-cls.pt`
- input: RAF-DB original full images
- epochs: `300`
- cloud target: NVIDIA `L4`
- image size during training: `224`

## Folder Purpose

- `scripts/prepare_rafdb_original_cls.py`
  - Builds a YOLOv8 classification dataset from RAF-DB original images.
- `setup_l4_env.sh`
  - Creates a Python virtual environment and installs PyTorch + Ultralytics for an L4 Linux machine.
- `train_l4_yolov8n_cls.sh`
  - Prepares the dataset and starts 300-epoch training.
  - If `runs/<run_name>/weights/last.pt` exists, it resumes automatically.
- `requirements.txt`
  - Python packages for this workspace.

## Expected RAF-DB Layout

The script expects the same dataset structure you already have locally:

- `Image-*/Image/original`
- `EmoLabel-*/EmoLabel/list_patition_label.txt`

## Recommended Cloud Workflow

1. Upload the whole `RAF-DB` folder to the cloud machine.
2. Enter this folder:

```bash
cd single_yolov8
```

3. Build the environment:

```bash
bash setup_l4_env.sh
source .venv/bin/activate
```

4. Start training:

```bash
export DATASET_ROOT=/path/to/RAF-DB
bash train_l4_yolov8n_cls.sh
```

If the prepared dataset already exists, the training script now reuses it automatically.
If `single_yolov8/runs/rafdb_original_yolov8n_cls_e300/weights/last.pt` exists, the script also resumes training automatically.

Force rebuilding the prepared dataset:

```bash
export FORCE_PREPARE=1
bash train_l4_yolov8n_cls.sh
```

Skip preparation completely and train directly:

```bash
export SKIP_PREPARE=1
bash train_l4_yolov8n_cls.sh
```

Disable automatic resume and force a fresh training start:

```bash
export AUTO_RESUME=0
bash train_l4_yolov8n_cls.sh
```

Use a different run name:

```bash
export RUN_NAME=rafdb_original_yolov8n_cls_trial2
bash train_l4_yolov8n_cls.sh
```

## Output

Training results will be written to:

```bash
single_yolov8/runs/rafdb_original_yolov8n_cls_e300
```

Prepared classification data will be written to:

```bash
single_yolov8/data/rafdb_original_cls
```

## Notes

- This workspace uses RAF-DB original images, not cropped face images.
- The prepared dataset uses class folders for `train`, `val`, and `test`, which Ultralytics classification training reads directly.
- On Linux, the prepare script tries to use symbolic links first to avoid duplicating image storage.
- The training script reuses `data/rafdb_original_cls` if `summary.json` already exists.
- The training script resumes from `runs/<RUN_NAME>/weights/last.pt` when available.
