#!/usr/bin/env bash
# Phase 0 baseline: квантовать TinyLlama-1.1B в 2-bit AQLM на 8 ГБ.
#
# TinyLlama-1.1B-Chat-v1.0:
#   ~2.2 GB в FP16, влезает целиком в 4060.
#   Llama-архитектура → совместима с main.py AQLM out-of-the-box.
#
# Параметры AQLM для 2-bit ~ 2 bpp:
#   num_codebooks=2, nbits_per_codebook=15, in_group_size=8
#   (стандартная конфигурация из README AQLM, та же что для Llama-2-7B)
#
# Минимальная калибровка чтобы влезть в 8 ГБ и быстро прогнать smoke-test:
#   nsamples=128, val_size=16, finetune_max_epochs=10
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/AQLM_upstream"

export MODEL_PATH="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
export DATASET="c4"                # RedPajama gated, используем allenai/c4
export SAVE_PATH="$ROOT/cache/quantized/tinyllama-1.1b-2bit-smoke"
export WANDB_DISABLED=true
export HF_HOME="$ROOT/cache/hf"

mkdir -p "$SAVE_PATH" "$HF_HOME"

# Используем локальный venv
PY="$ROOT/.venv/bin/python"

echo "=== Smoke-test квантования TinyLlama-1.1B → 2-bit AQLM ==="
echo "Output: $SAVE_PATH"

"$PY" main.py "$MODEL_PATH" "$DATASET" \
    --nsamples=128 \
    --val_size=16 \
    --num_codebooks=2 \
    --nbits_per_codebook=15 \
    --in_group_size=8 \
    --out_group_size=1 \
    --relative_mse_tolerance=0.01 \
    --finetune_max_epochs=10 \
    --finetune_early_stop=3 \
    --finetune_keep_best \
    --finetune_batch_size=4 \
    --local_batch_size=1 \
    --finetune_lr=1e-4 \
    --offload_activations \
    --save="$SAVE_PATH" \
    --dtype=bfloat16 \
    --model_seqlen=2048 \
    2>&1 | tee "$ROOT/logs/baseline_tinyllama_$(date +%Y%m%d_%H%M%S).log"

echo "=== Готово. Квантованная модель: $SAVE_PATH ==="
