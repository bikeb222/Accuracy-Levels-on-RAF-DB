$ErrorActionPreference = "Stop"

$projectDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$runsDir = Join-Path $projectDir "runs"
$latestRun = Get-ChildItem $runsDir -Directory |
  Where-Object { Test-Path (Join-Path $_.FullName "history.json") } |
  Sort-Object LastWriteTime -Descending |
  Select-Object -First 1
if (-not $latestRun) {
  throw "No run directory found under $runsDir"
}

Get-Content (Join-Path $latestRun.FullName "history.json") -Tail 20
