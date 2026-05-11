#!/usr/bin/env bash
# Sweep по rank для joint training (codebooks + UV).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
STUDENT="ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16"
CACHE="cache/teacher/phi3_mini_fp_full"
OUTDIR="results/phase3_joint"
mkdir -p "$OUTDIR"
export PATH="$ROOT/.venv/bin:$PATH"
export HF_HOME="$ROOT/cache/hf"
export PYTHONPATH="$ROOT/src"
PY="$ROOT/.venv/bin/python"

# Already have rank=16 — copy
cp -f results/phase3/joint_r16.eval.json "$OUTDIR/joint_r16.eval.json" 2>/dev/null || true
cp -f results/phase3/joint_r16.pt "$OUTDIR/joint_r16.pt" 2>/dev/null || true

for RANK in 8 32 64; do
    name="joint_r${RANK}"
    OUT="$OUTDIR/${name}.json"
    EVAL="$OUTDIR/${name}.eval.json"
    if [ ! -f "$OUT" ]; then
        $PY scripts/run_joint_kd_resaq.py \
            --student "$STUDENT" --teacher-cache "$CACHE" \
            --out "$OUT" \
            --rank $RANK --init-scale 1e-3 \
            --lr-codebooks 5e-6 --lr-uv 5e-5 \
            --steps 50 --temperature 2.0 2>&1 | tail -5
    fi
    if [ ! -f "$EVAL" ]; then
        $PY scripts/eval_joint.py \
            --base-model "$STUDENT" --tuned-state "${OUT%.json}.pt" \
            --rank $RANK --init-scale 1e-3 \
            --datasets wikitext2 --seqlen 2048 \
            --out "$EVAL" 2>&1 | tail -3
    fi
done

$PY -c "
import json, glob
results = {}
for f in sorted(glob.glob('$OUTDIR/*.eval.json')):
    d = json.load(open(f))
    name = f.split('/')[-1].replace('.eval.json','')
    results[name] = d['ppl_wikitext2']
print('===== Joint rank sweep =====')
print('  7.8241  baseline_no_pv')
print('  7.8016  phase1_best_codebooks_only')
for name, ppl in sorted(results.items(), key=lambda kv: kv[1]):
    print(f'  {ppl:.4f}  {name}')
with open('$OUTDIR/summary.json','w') as f:
    json.dump(results, f, indent=2)
"
