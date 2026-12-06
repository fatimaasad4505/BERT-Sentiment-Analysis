# Starts the demo offline on this laptop and opens the browser.
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File scripts\run_demo.ps1 [-Port 7861]
param([int]$Port = 7860)
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
$py = Join-Path $root ".venv-demo\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Run scripts\setup_demo.ps1 first (.venv-demo is missing)." -ForegroundColor Red
    exit 1
}
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:GRADIO_ANALYTICS_ENABLED = "False"
& $py (Join-Path $root "app\app.py") --port $Port --open
