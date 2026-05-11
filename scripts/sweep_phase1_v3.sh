#!/usr/bin/env bash
# Phase 1 v3: full logits + reverse-KL.
# Гипотезы:
#   - reverse-KL (≡ upstream) даст направление обучения т.к. это и есть PV-Tuning loss
#   - full logits (vs top-128) даст более качественный gradient
#   - mixed forward+reverse — компромисс
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STUDENT="ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16"
CACHE="cache/teacher/phi3_mini_fp_full"
OUTDIR="results/sweep_kd_v_phi3_v3"
mkdir -p "$OUTDIR"

export PATH="$ROOT/.venv/bin:$PATH"
export HF_HOME="$ROOT/cache/hf"
export PYTHONPATH="$ROOT/src"
PY="$ROOT/.venv/bin/python"

STEPS=${STEPS:-50}
BATCH=${BATCH:-1}
LR=${LR:-1e-5}

declare -A CONFIGS=(
    [reverse_T1]="--kd-forward-weight 0.0 --kd-reverse-weight 1.0 --temperature 1.0"
    [reverse_T2]="--kd-forward-weight 0.0 --kd-reverse-weight 1.0 --temperature 2.0"
    [mixed_T1]="--kd-forward-weight 0.5 --kd-reverse-weight 0.5 --temperature 1.0"
    [forward_full_T2]="--kd-forward-weight 1.0 --kd-reverse-weight 0.0 --temperature 2.0"
)

cp -f results/sweep_kd_v_phi3/baseline_no_pv.json "$OUTDIR/baseline_no_pv.json" 2>/dev/null || true
cp -f results/phi3_mini_aqlm_pv_2bit_baseline.json "$OUTDIR/reference_with_pv.json" 2>/dev/null || true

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
            --lr "$LR" --steps "$STEPS" --batch-size "$BATCH" \
            --log-every 10 \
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

# Summary
$PY -c "
import json, glob
results = {}
for f in glob.glob('$OUTDIR/*.eval.json') + glob.glob('$OUTDIR/baseline_no_pv.json') + glob.glob('$OUTDIR/reference_with_pv.json'):
    d = json.load(open(f))
    name = f.split('/')[-1].replace('.eval.json','').replace('.json','')
    if 'ppl_wikitext2' in d:
        results[name] = d['ppl_wikitext2']
sorted_items = sorted(results.items(), key=lambda kv: kv[1])
print('===== Phase 1 v3 Summary (PPL Wiki2) =====')
for name, ppl in sorted_items:
    print(f'  {ppl:7.4f}  {name}')
with open('$OUTDIR/summary.json','w') as f:
    json.dump(results, f, indent=2)
"
