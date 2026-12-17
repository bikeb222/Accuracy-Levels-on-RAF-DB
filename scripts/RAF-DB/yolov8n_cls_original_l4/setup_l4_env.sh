#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

$PYTHON_BIN -m venv "$VENV_DIR"
source "$VENV_DIR/bin/activate"

python -m pip install --upgrade pip setuptools wheel

# CUDA 12.1 wheels are a safe default on most L4 Ubuntu images.
pip install --index-url https://download.pytorch.org/whl/cu121 torch torchvision
pip install -r requirements.txt

python - <<'PY'
import torch
import ultralytics
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
print("gpu", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("ultralytics", ultralytics.__version__)
PY
