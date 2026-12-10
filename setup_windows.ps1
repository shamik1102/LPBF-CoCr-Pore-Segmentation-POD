# One-time setup of the CoCr pipeline on the RTX 3090 PC (native Windows). 2026-11-23.
# Run from this folder in PowerShell (no admin needed):
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# It: checks the NVIDIA driver, installs Python 3.11 for this user if missing (winget), creates .\venv,
# installs PyTorch 2.5.1 (CUDA 12.4 build, which brings its own CUDA runtime) and the other packages,
# registers a Jupyter kernel, then runs code\check_pc.py. Safe to run again.
$ErrorActionPreference = "Stop"
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Here

Write-Host "== 1. NVIDIA driver"
try { nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv } catch {
    Write-Host "nvidia-smi not found: install the NVIDIA Game Ready or Studio driver for the RTX 3090 from nvidia.com, then run this again."
    exit 1
}

Write-Host "== 2. Python 3.11"
$py = $null
try { $v = & py -3.11 --version 2>$null; if ($LASTEXITCODE -eq 0) { $py = "py -3.11" } } catch {}
if (-not $py) {
    Write-Host "Python 3.11 not found; installing for this user with winget"
    winget install -e --id Python.Python.3.11 --scope user --accept-package-agreements --accept-source-agreements
    $env:Path = [Environment]::GetEnvironmentVariable("Path", "User") + ";" + [Environment]::GetEnvironmentVariable("Path", "Machine")
    $py = "py -3.11"
}

Write-Host "== 3. virtual environment .\venv"
if (-not (Test-Path "$Here\venv\Scripts\python.exe")) { & py -3.11 -m venv "$Here\venv" }
$VPY = "$Here\venv\Scripts\python.exe"
& $VPY -m pip install --upgrade pip

Write-Host "== 4. PyTorch (CUDA 12.4 build) and packages"
& $VPY -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
& $VPY -m pip install -r "$Here\code\requirements.txt"
& $VPY -m ipykernel install --user --name cocr-3090 --display-name "CoCr (3090 venv)"
& $VPY -m pip freeze | Out-File -Encoding utf8 "$Here\code\pip_freeze.txt"

Write-Host "== 5. check"
$env:PYTHONUTF8 = "1"
Set-Location "$Here\code"
& $VPY check_pc.py
Write-Host ""
Write-Host "Setup done. Next: copy the Drive files (START_HERE.md, step 2), then open code\aim4_local_3090.ipynb with the 'CoCr (3090 venv)' kernel:"
Write-Host "  $VPY -m notebook code\aim4_local_3090.ipynb"
