#!/usr/bin/env bash
# Setup-скрипт для A100 80GB RunPod (Ubuntu 22.04, Python 3.11).
# Запускается на pod после rsync кода.
set -euo pipefail

cd /workspace/aqlm

echo "[setup] установка uv..."
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "[setup] создаём venv через uv..."
uv venv --python 3.11

echo "[setup] устанавливаем deps из pyproject.toml..."
uv pip install -e .

echo "[setup] устанавливаем aqlm 1.1.7 (не в pyproject)..."
uv pip install aqlm==1.1.7

echo "[setup] HF cache → /workspace/cache/hf"
mkdir -p /workspace/cache/hf /workspace/cache/teacher /workspace/logs
export HF_HOME="/workspace/cache/hf"

echo "[setup] установка py-spy для отладки (опционально)..."
uv pip install py-spy

echo "[setup] проверка GPU и torch..."
.venv/bin/python -c "
import torch
print(f'torch: {torch.__version__}')
print(f'cuda available: {torch.cuda.is_available()}')
print(f'device: {torch.cuda.get_device_name(0)}')
print(f'total vram: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
import transformers; print(f'transformers: {transformers.__version__}')
import aqlm; print(f'aqlm: {aqlm.__file__}')
"

echo "[setup] DONE. CD /workspace/aqlm и активируйте venv."
