#!/usr/bin/env bash
# Phase 1 v4: micro-sweep по lr вокруг лучшей (reverse_T2 lr=1e-5).
# Цель: найти optimal lr для reverse-KL.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STUDENT="ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16"
CACHE="cache/teacher/phi3_mini_fp_full"
OUTDIR="results/sweep_kd_v_phi3_v4"
mkdir -p "$OUTDIR"

export PATH="$ROOT/.venv/bin:$PATH"
export HF_HOME="$ROOT/cache/hf"
export PYTHONPATH="$ROOT/src"
PY="$ROOT/.venv/bin/python"

BASE_ARGS="--kd-forward-weight 0.0 --kd-reverse-weight 1.0 --temperature 2.0"

declare -A CONFIGS=(
    [rev_T2_lr2e5]="$BASE_ARGS --lr 2e-5 --steps 50"
    [rev_T2_lr5e6]="$BASE_ARGS --lr 5e-6 --steps 50"
    [rev_T2_lr1e5_s100]="$BASE_ARGS --lr 1e-5 --steps 100"
    [rev_T4_lr1e5]="--kd-forward-weight 0.0 --kd-reverse-weight 1.0 --temperature 4.0 --lr 1e-5 --steps 50"
)

cp -f results/sweep_kd_v_phi3/baseline_no_pv.json "$OUTDIR/baseline_no_pv.json" 2>/dev/null || true
cp -f results/phi3_mini_aqlm_pv_2bit_baseline.json "$OUTDIR/reference_with_pv.json" 2>/dev/null || true
cp -f results/sweep_kd_v_phi3_v3/reverse_T2.eval.json "$OUTDIR/rev_T2_lr1e5_s50.eval.json" 2>/dev/null || true

for name in "${!CONFIGS[@]}"; do
    echo "===== Config: $name ====="
    OUT_JSON="$OUTDIR/${name}.json"
    STATE_PT="${OUT_JSON%.json}.pt"
    if [ -f "$OUT_JSON" ]; then
        echo "  $OUT_JSON exists, skipping train"
    else
        $PY scripts/run_kd_v_tune.py \
            --student "$STUDENT" \
            --teacher-cache "$CACHE" \
            --out "$OUT_JSON" \
            ${CONFIGS[$name]} \
            --batch-size 1 --log-every 10 \
            2>&1 | tee "$OUTDIR/${name}.train.log"
    fi
    EVAL_JSON="$OUTDIR/${name}.eval.json"
    if [ -f "$EVAL_JSON" ]; then
        echo "  $EVAL_JSON exists, skipping eval"
    else
        $PY scripts/eval_tuned_aqlm.py \
            --base-model "$STUDENT" \
            --tuned-state "$STATE_PT" \
            --datasets wikitext2 --seqlen 2048 \
            --trust-remote-code \
            --out "$EVAL_JSON" 2>&1 | tail -3
    fi
done

$PY -c "
import json, glob
results = {}
for f in glob.glob('$OUTDIR/*.eval.json') + glob.glob('$OUTDIR/baseline_no_pv.json') + glob.glob('$OUTDIR/reference_with_pv.json'):
    d = json.load(open(f))
    name = f.split('/')[-1].replace('.eval.json','').replace('.json','')
    if 'ppl_wikitext2' in d:
        results[name] = d['ppl_wikitext2']
sorted_items = sorted(results.items(), key=lambda kv: kv[1])
print('===== Phase 1 v4 Summary =====')
for name, ppl in sorted_items:
    print(f'  {ppl:7.4f}  {name}')
with open('$OUTDIR/summary.json','w') as f:
    json.dump(results, f, indent=2)
"
