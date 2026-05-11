#!/usr/bin/env bash
# Phase 1 v5: seed variation на best config.
# Цель: понять — улучшение −0.022 это real signal или std random?
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STUDENT="ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16"
CACHE="cache/teacher/phi3_mini_fp_full"
OUTDIR="results/sweep_kd_v_phi3_v5"
mkdir -p "$OUTDIR"

export PATH="$ROOT/.venv/bin:$PATH"
export HF_HOME="$ROOT/cache/hf"
export PYTHONPATH="$ROOT/src"
PY="$ROOT/.venv/bin/python"

BASE="--kd-forward-weight 0.0 --kd-reverse-weight 1.0 --temperature 2.0 --lr 5e-6 --steps 50 --batch-size 1 --log-every 10"

for SEED in 7 13 42; do
    name="rev_T2_lr5e6_seed$SEED"
    echo "===== Config: $name ====="
    OUT_JSON="$OUTDIR/${name}.json"
    STATE_PT="${OUT_JSON%.json}.pt"
    if [ -f "$OUT_JSON" ]; then continue; fi
    $PY scripts/run_kd_v_tune.py \
        --student "$STUDENT" --teacher-cache "$CACHE" \
        --out "$OUT_JSON" $BASE --seed "$SEED" \
        2>&1 | tee "$OUTDIR/${name}.train.log"
    $PY scripts/eval_tuned_aqlm.py \
        --base-model "$STUDENT" --tuned-state "$STATE_PT" \
        --datasets wikitext2 --seqlen 2048 --trust-remote-code \
        --out "$OUTDIR/${name}.eval.json" 2>&1 | tail -3
done

# Best previous run (seed=42)
cp -f results/sweep_kd_v_phi3_v4/rev_T2_lr5e6.eval.json "$OUTDIR/rev_T2_lr5e6_seed42_v4.eval.json" 2>/dev/null || true

$PY -c "
import json, glob, statistics
ppls = []
for f in sorted(glob.glob('$OUTDIR/*.eval.json')):
    d = json.load(open(f))
    name = f.split('/')[-1].replace('.eval.json','')
    p = d['ppl_wikitext2']
    ppls.append(p)
    print(f'  {p:.4f}  {name}')
if len(ppls) >= 2:
    print(f'')
    print(f'  mean: {statistics.mean(ppls):.4f}')
    print(f'  std:  {statistics.stdev(ppls):.4f}')
    print(f'  baseline: 7.8241')
    print(f'  best improvement vs baseline: {7.8241 - min(ppls):.4f}')
    print(f'  worst case: {7.8241 - max(ppls):.4f}')
"
