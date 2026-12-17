#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# 整理包版本: 原脚本放在 dataset/RAF-DB/yolov8n_cls_original/ 下，默认 DATASET_ROOT=$ROOT_DIR/..；
# 在整理包里那会指向 scripts/RAF-DB，所以这里改为必须显式设置 DATASET_ROOT。
if [[ -z "${DATASET_ROOT:-}" ]]; then
  echo "Please set DATASET_ROOT to the RAF-DB root (the folder containing Image-*/ and EmoLabel-*/)." >&2
  exit 1
fi
# 整理包里 prepare 脚本位于上一级 scripts/RAF-DB/
PREPARE_SCRIPT="${PREPARE_SCRIPT:-$ROOT_DIR/../prepare_rafdb_original_cls.py}"
PREPARED_DIR="${PREPARED_DIR:-$ROOT_DIR/data/rafdb_original_cls}"
RUNS_DIR="${RUNS_DIR:-$ROOT_DIR/runs}"
RUN_NAME="${RUN_NAME:-rafdb_original_yolov8n_cls_e300}"
WEIGHTS_DIR="$RUNS_DIR/$RUN_NAME/weights"
LAST_CKPT="$WEIGHTS_DIR/last.pt"
PYTHON_BIN="${PYTHON_BIN:-python}"
FORCE_PREPARE="${FORCE_PREPARE:-0}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
AUTO_RESUME="${AUTO_RESUME:-1}"

mkdir -p "$RUNS_DIR"

if [[ "$SKIP_PREPARE" == "1" ]]; then
  echo "Skipping dataset preparation because SKIP_PREPARE=1"
elif [[ -f "$PREPARED_DIR/summary.json" && "$FORCE_PREPARE" != "1" ]]; then
  echo "Using existing prepared dataset at $PREPARED_DIR"
  echo "Set FORCE_PREPARE=1 if you want to rebuild it."
else
  echo "Preparing RAF-DB original-image dataset at $PREPARED_DIR"
  $PYTHON_BIN "$PREPARE_SCRIPT" \
    --dataset-root "$DATASET_ROOT" \
    --output-dir "$PREPARED_DIR" \
    --val-ratio 0.1 \
    --seed 42 \
    --symlink
fi

if [[ "$AUTO_RESUME" == "1" && -f "$LAST_CKPT" ]]; then
  echo "Found resumable checkpoint at $LAST_CKPT"
  echo "Resuming training for run '$RUN_NAME'"
  yolo classify train \
    resume \
    model="$LAST_CKPT" \
    device=0 \
    workers=4 \
    patience=80
else
  if [[ "$AUTO_RESUME" == "1" ]]; then
    echo "No checkpoint found at $LAST_CKPT"
    echo "Starting a new training run '$RUN_NAME'"
  else
    echo "AUTO_RESUME=0, starting a new training run '$RUN_NAME'"
  fi

  yolo classify train \
    model=yolov8n-cls.pt \
    data="$PREPARED_DIR" \
    imgsz=640 \
    epochs=300 \
    batch=64 \
    workers=4 \
    device=0 \
    pretrained=True \
    amp=True \
    patience=80 \
    project="$RUNS_DIR" \
    name="$RUN_NAME" \
    exist_ok=True
fi
