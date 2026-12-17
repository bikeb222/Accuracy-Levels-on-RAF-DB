$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$pythonExe = "python"
$runsDir = Join-Path $projectDir "runs"

$latestRun = Get-ChildItem $runsDir -Directory |
  Where-Object { Test-Path (Join-Path $_.FullName "checkpoints") } |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 1
if (-not $latestRun) {
  throw "No run directory found under $runsDir"
}

$bestCheckpoint = Join-Path $latestRun.FullName "checkpoints\best.pt"
$lastCheckpoint = Join-Path $latestRun.FullName "checkpoints\last.pt"
$checkpointPath = if (Test-Path $bestCheckpoint) { $bestCheckpoint } elseif (Test-Path $lastCheckpoint) { $lastCheckpoint } else { $null }
if (-not $checkpointPath) {
  throw "No checkpoint found under $($latestRun.FullName)\checkpoints"
}

Write-Host "Using checkpoint: $checkpointPath"

& $pythonExe "$projectDir\scripts\train_efficientface.py" `
  --config "$projectDir\configs\train_local_continue30.json" `
  --checkpoint $checkpointPath
