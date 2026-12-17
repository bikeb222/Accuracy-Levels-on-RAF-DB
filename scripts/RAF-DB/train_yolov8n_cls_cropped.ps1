$ErrorActionPreference = "Stop"

# 整理包版本: 脚本位于 scripts/RAF-DB/，路径已按整理包布局调整。
# 数据仍生成到原始工作区（与 configs/paths.yaml 的 rafdb_root 一致）；训练输出写到整理包 runs/RAF-DB，避免覆盖原始 run。
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path          # <整理包>\scripts\RAF-DB
$PackageRoot = Split-Path -Parent (Split-Path -Parent $ProjectRoot)     # <整理包>
$DatasetRoot = ".\dataset\RAF-DB"

$Python = "python"
$DataDir = Join-Path $DatasetRoot "yolov8n_cls_cropped\data\rafdb_face_cls_100"
$Script = Join-Path $ProjectRoot "prepare_rafdb_yolov8_cls.py"
$PretrainedWeights = Join-Path $PackageRoot "models\pretrained\yolov8n-cls.pt"
$RunsDir = Join-Path $PackageRoot "runs\RAF-DB"

Write-Host "Preparing 100x100 cropped-face RAF-DB dataset..."
& $Python $Script `
  --dataset-root $DatasetRoot `
  --output-dir $DataDir `
  --image-size 100 `
  --val-ratio 0.1 `
  --margin-ratio 0.15 `
  --seed 42

Write-Host "Starting YOLOv8n classification training..."
& yolo classify train `
  model=$PretrainedWeights `
  data=$DataDir `
  imgsz=100 `
  epochs=300 `
  batch=64 `
  workers=4 `
  device=0 `
  pretrained=True `
  amp=True `
  patience=50 `
  project=$RunsDir `
  name=rafdb_yolov8n_cls_100_face_e300 `
  exist_ok=True
