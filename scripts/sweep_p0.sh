#!/usr/bin/env bash
# P0: закрепление hybrid-результата
#   P0.1 seed variation для r=8 (seeds 7, 13 — seed=42 уже есть)
#   P0.2 rank sweep r=4, r=2
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
STUDENT="ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16"
CACHE="cache/teacher/phi3_mini_fp_full"
OUTDIR="results/phase3_joint_v2"
mkdir -p "$OUTDIR"
export PATH="$ROOT/.venv/bin:$PATH"
export HF_HOME="$ROOT/cache/hf"
export PYTHONPATH="$ROOT/src"
PY="$ROOT/.venv/bin/python"

# Скопировать seed=42 r=8 baseline для удобства
cp -f results/phase3_joint/joint_r8.eval.json "$OUTDIR/joint_r8_seed42.eval.json" 2>/dev/null || true
cp -f results/phase3_joint/joint_r8.pt "$OUTDIR/joint_r8_seed42.pt" 2>/dev/null || true

run_one () {
    local RANK=$1
    local SEED=$2
    local name="joint_r${RANK}_seed${SEED}"
    local OUT="$OUTDIR/${name}.json"
    local EVAL="$OUTDIR/${name}.eval.json"
    if [ -f "$EVAL" ]; then
        echo "[skip] $name (eval exists)"
        return
    fi
    if [ ! -f "$OUT" ]; then
        echo "[train] $name"
        $PY scripts/run_joint_kd_resaq.py \
            --student "$STUDENT" --teacher-cache "$CACHE" \
            --out "$OUT" \
            --rank $RANK --init-scale 1e-3 \
            --lr-codebooks 5e-6 --lr-uv 5e-5 \
            --steps 50 --temperature 2.0 --seed $SEED 2>&1 | tail -5
    fi
    echo "[eval]  $name"
    $PY scripts/eval_joint.py \
        --base-model "$STUDENT" --tuned-state "${OUT%.json}.pt" \
        --rank $RANK --init-scale 1e-3 \
        --datasets wikitext2 --seqlen 2048 \
        --out "$EVAL" 2>&1 | tail -3
}

# P0.1: r=8 seeds 7, 13
run_one 8 7
run_one 8 13

# P0.2: r=4, r=2 (seed=42)
run_one 4 42
run_one 2 42

$PY -c "
import json, glob, statistics
out_dir = '$OUTDIR'
files = sorted(glob.glob(f'{out_dir}/*.eval.json'))
results = {}
for f in files:
    d = json.load(open(f))
    name = f.split('/')[-1].replace('.eval.json','')
    results[name] = d['ppl_wikitext2']
print('===== P0 sweep =====')
print('  7.8241  baseline_no_pv')
print('  7.8016  phase1_best (codebooks only)')
print('  7.7959  joint_r8_seed42 (previous best)')
for name, ppl in sorted(results.items(), key=lambda kv: kv[1]):
    print(f'  {ppl:.4f}  {name}')

# stats для r=8 seeds 7,13,42
r8 = [results.get(f'joint_r8_seed{s}') for s in (7,13,42)]
r8 = [v for v in r8 if v is not None]
if len(r8) >= 2:
    mean, std = statistics.mean(r8), statistics.stdev(r8)
    delta = mean - 7.8241
    sigma = abs(delta) / (std / (len(r8)**0.5)) if std > 0 else float('inf')
    print(f'\\n  r=8 seed variation: mean={mean:.4f} std={std:.4f} Δ={delta:+.4f} ({sigma:.1f}σ)')

with open(f'{out_dir}/summary.json','w') as f:
    json.dump(results, f, indent=2)
"
