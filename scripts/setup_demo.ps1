# One-time setup of the demo laptop: creates .venv-demo, installs the pinned packages, runs the check.
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File scripts\setup_demo.ps1 [-SkipInstall]
param([switch]$SkipInstall)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

& py -3.12 --version 2>$null | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Python 3.12 was not found (the 'py -3.12' command failed)." -ForegroundColor Red
    Write-Host "Install Python 3.12 from https://www.python.org/downloads/ (tick 'Install launcher for all users'), then run this script again."
    exit 1
}

$py = Join-Path $root ".venv-demo\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Creating .venv-demo ..."
    & py -3.12 -m venv (Join-Path $root ".venv-demo")
    if ($LASTEXITCODE -ne 0) { exit 1 }
} else {
    Write-Host ".venv-demo already exists, reusing it."
}

if (-not $SkipInstall) {
    Write-Host "Installing packages (needs internet, a few minutes) ..."
    & $py -m pip install -r (Join-Path $root "requirements-demo.txt")
    if ($LASTEXITCODE -ne 0) { Write-Host "pip install failed." -ForegroundColor Red; exit 1 }
}

$missing = @()
foreach ($k in "bert", "distilbert", "svm", "lr", "nb") {
    if (-not (Test-Path (Join-Path $root "models\demo\$k\demo_config.json"))) { $missing += $k }
}
if ($missing.Count -gt 0) {
    Write-Host "Missing model folders: $($missing -join ', ')" -ForegroundColor Red
    Write-Host "Copy the folders models\demo\<name> from the USB drive into $root\models\demo\ (all 5: bert, distilbert, svm, lr, nb), then run this script again."
    exit 1
}

$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
& $py (Join-Path $root "scripts\check_demo.py")
exit $LASTEXITCODE
