#!/usr/bin/env bash
# P0.5 — replication best hybrid joint config на gemma-2b.
# Цель: показать что метод работает не только для Phi-3-mini.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="$ROOT/.venv/bin:$PATH"
export HF_HOME="$ROOT/cache/hf"
export PYTHONPATH="$ROOT/src"
export PYTHONUNBUFFERED=1
PY="$ROOT/.venv/bin/python"

STUDENT="ISTA-DASLab/gemma-2b-AQLM-2Bit-1x16-hf"
FP="google/gemma-2b"
CACHE="cache/teacher/gemma2b_fp_full"
OUTDIR="results/phase_replication_gemma2b"
mkdir -p "$OUTDIR"

echo "[$(date +%H:%M:%S)] === step 1: build teacher cache ==="
if [ ! -d "$CACHE" ]; then
    $PY scripts/build_teacher_cache.py \
        --model "$FP" \
        --out "$CACHE" \
        --calib-dataset c4 \
        --n-samples 64 --seqlen 256 \
        --chunk-size 1 \
        --topk-logits 0 \
        --dtype bf16 --device cuda \
        --trust-remote-code 2>&1 | grep -E "shard|Done|Loading|Error" | tail -10
fi

echo "[$(date +%H:%M:%S)] === step 2: baseline eval AQLM (no tuning) ==="
if [ ! -f "$OUTDIR/baseline.json" ]; then
    $PY -c "
import sys, json, math, torch
sys.path.insert(0, 'src')
sys.path.insert(0, 'scripts')
from transformers import AutoModelForCausalLM, AutoTokenizer
from aqlm_rnd.data import EVAL_LOADERS
tok = AutoTokenizer.from_pretrained('$STUDENT', trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained('$STUDENT', torch_dtype=torch.bfloat16, trust_remote_code=True, device_map='cuda', low_cpu_mem_usage=True)
model.eval()
ids = EVAL_LOADERS['wikitext2'](tok, 2048)
if ids.dim() == 1: ids = ids.unsqueeze(0)
n_seq = ids.shape[1] // 2048
nlls = []
with torch.no_grad():
    for i in range(n_seq):
        batch = ids[:, i*2048:(i+1)*2048].to('cuda')
        out = model(batch, labels=batch)
        nlls.append(out.loss.float() * 2048)
ppl = math.exp(torch.stack(nlls).sum().item() / (n_seq * 2048))
print(f'gemma-2b AQLM baseline PPL Wiki2: {ppl:.4f}')
with open('$OUTDIR/baseline.json', 'w') as f: json.dump({'ppl_wikitext2': ppl}, f, indent=2)
"
fi

echo "[$(date +%H:%M:%S)] === step 3: train hybrid joint r=4 ==="
$PY scripts/run_joint_kd_resaq.py \
    --student "$STUDENT" --teacher-cache "$CACHE" \
    --out "$OUTDIR/joint_r4.json" \
    --rank 4 --init-scale 1e-3 \
    --lr-codebooks 5e-6 --lr-uv 5e-5 \
    --steps 50 --temperature 2.0 --seed 42 2>&1 | tail -5

echo "[$(date +%H:%M:%S)] === step 4: eval tuned ==="
$PY scripts/eval_joint.py \
    --base-model "$STUDENT" --tuned-state "$OUTDIR/joint_r4.pt" \
    --rank 4 --init-scale 1e-3 \
    --datasets wikitext2 --seqlen 2048 \
    --out "$OUTDIR/joint_r4.eval.json" 2>&1 | tail -3

echo "[$(date +%H:%M:%S)] === DONE ==="
echo "Baseline:"
cat "$OUTDIR/baseline.json"
echo
echo "Tuned r=4:"
cat "$OUTDIR/joint_r4.eval.json"
