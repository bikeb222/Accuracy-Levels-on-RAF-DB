$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = "python"

& $pythonExe "$projectDir\scripts\train_efficientface.py" `
  --config "$projectDir\configs\train_local.json"
