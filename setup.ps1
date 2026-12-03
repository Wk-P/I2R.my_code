# One-step dev setup on Windows: .venv with the pinned packages (torch cu128), editable install, self-check.
#
#   .\setup.ps1              create / update .venv, then quick self-check + a short training run (~2 min)
#   .\setup.ps1 -NoTrain     skip the training run
#   .\setup.ps1 -Recreate    delete .venv first
#
# Needs: an NVIDIA driver (for GPU training; CPU-only works too) and uv (recommended,
# https://docs.astral.sh/uv/) or Python 3.12 from python.org (py launcher). First run downloads ~3 GB (PyTorch).
param([switch]$NoTrain, [switch]$Recreate)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
function Say($m) { Write-Host "`n== $m" -ForegroundColor Cyan }
function Run { & $args[0] @($args | Select-Object -Skip 1); if ($LASTEXITCODE) { throw "failed ($LASTEXITCODE): $args" } }

$py = ".venv\Scripts\python.exe"
$uv = Get-Command uv -ErrorAction SilentlyContinue
if ($Recreate -and (Test-Path .venv)) { Say "removing .venv"; Remove-Item -Recurse -Force .venv }

Say "1/3 Python 3.12 environment (.venv)"
if (-not (Test-Path $py)) {
    if ($uv) { Run uv venv .venv --python 3.12 --seed }
    elseif (Get-Command py -ErrorAction SilentlyContinue) { Run py -3.12 -m venv .venv }
    else { throw "need uv (winget install astral-sh.uv) or Python 3.12 (py launcher)" }
}
Run $py --version

Say "2/3 packages (requirements.txt, torch 2.10.0+cu128) + editable install of src/"
if ($uv) {
    Run uv pip install --python $py -r requirements.txt --index-strategy unsafe-best-match
    Run uv pip install --python $py -e . --no-deps
} else {
    Run $py -m pip install -r requirements.txt
    Run $py -m pip install -e . --no-deps
}

Say "3/3 self-check"
$check = @("src\scripts\selfcheck.py"); if (-not $NoTrain) { $check += "--train" }
& $py @check
if ($LASTEXITCODE) { throw "self-check failed" }
Write-Host "`nready. activate with: .venv\Scripts\Activate.ps1" -ForegroundColor Green
