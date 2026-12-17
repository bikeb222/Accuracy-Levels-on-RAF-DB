$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$datasetRoot = Join-Path $projectDir "../../../dataset/RAF-DB"
$pythonExe = "python"

& $pythonExe "$projectDir\scripts\prepare_rafdb.py" `
  --dataset-root $datasetRoot `
  --output-dir "$projectDir\data\processed\rafdb_official_crop_margin15_224" `
  --image-size 224 `
  --val-ratio 0.1 `
  --margin-ratio 0.15 `
  --seed 42
