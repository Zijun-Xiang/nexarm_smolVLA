# Creates .venv in the repo root and installs LeRobot 0.7.0 + SmolVLA + this plugin.
# Run from the repo root:  powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path .venv)) { uv venv --python 3.12 .venv }
$py = Join-Path $root ".venv\Scripts\python.exe"
# CUDA build of torch first (the default Windows wheel on PyPI is CPU-only).
uv pip install --python $py torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python $py -e ".[dev]"
& $py -c "import torch, lerobot; print('torch', torch.__version__, 'cuda', torch.cuda.is_available()); print('lerobot', lerobot.__version__)"
