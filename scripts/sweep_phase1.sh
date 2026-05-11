#!/usr/bin/env bash
# Phase 1 KD-V-tune sweep на Phi-3-mini-AQLM-без-PV.
#
# 4 конфигурации:
#   A. Pure reverse-KL (≡ upstream baseline)        α=0, γ=1, T=1
#   B. Mixed 50/50                                    α=0.5, γ=0.5, T=1
#   C. Pure forward-KL (наш main whitespace)          α=1, γ=0, T=1
#   D. Pure reverse + higher T (Hinton-style)         α=0, γ=1, T=2
#
# После каждого train — eval PPL на Wiki2 через eval_tuned_aqlm.py.
# Итоговая сводка в results/sweep_kd_v_phi3/summary.json
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STUDENT="ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16"
CACHE="cache/teacher/phi3_mini_fp"
OUTDIR="results/sweep_kd_v_phi3"
mkdir -p "$OUTDIR"

export PATH="$ROOT/.venv/bin:$PATH"
export HF_HOME="$ROOT/cache/hf"
export PYTHONPATH="$ROOT/src"
PY="$ROOT/.venv/bin/python"

STEPS=${STEPS:-100}
LR=${LR:-1e-4}
BATCH=${BATCH:-1}

# Поскольку у нас top-k cache (не full logits), reverse-KL некорректен.
# Используем topk-KL для всех конфигураций — это означает только forward-KL.
# Для proper reverse-KL sweep нужен cache без topk (полные logits на диск ~ 4 GB).
# Решение: переделать первый запуск чтобы сначала forward-KL only (наш whitespace),
# и если будет улучшение vs baseline — это и есть Phase 1 success.

declare -A CONFIGS=(
    [forward_kl]="--kd-forward-weight 1.0 --kd-reverse-weight 0.0 --temperature 1.0 --use-topk-kl"
    [forward_kl_T2]="--kd-forward-weight 1.0 --kd-reverse-weight 0.0 --temperature 2.0 --use-topk-kl"
    [forward_kl_T4]="--kd-forward-weight 1.0 --kd-reverse-weight 0.0 --temperature 4.0 --use-topk-kl"
)

# Baselines (без tuning)
echo "===== Baselines ====="
$PY scripts/eval_ppl.py --model "$STUDENT" --datasets wikitext2 --seqlen 2048 --dtype bf16 \
    --trust-remote-code --out "$OUTDIR/baseline_no_pv.json" 2>&1 | tail -3

# PV-Tuned reference уже у нас в results/phi3_mini_aqlm_pv_2bit_baseline.json (7.113)
cp -f "results/phi3_mini_aqlm_pv_2bit_baseline.json" "$OUTDIR/reference_with_pv.json" 2>/dev/null || true

for name in "${!CONFIGS[@]}"; do
    echo "===== Config: $name ====="
    OUT_JSON="$OUTDIR/${name}.json"
    if [ -f "$OUT_JSON" ]; then
        echo "  $OUT_JSON exists, skipping train"
    else
        $PY scripts/run_kd_v_tune.py \
            --student "$STUDENT" \
            --teacher-cache "$CACHE" \
            --out "$OUT_JSON" \
            ${CONFIGS[$name]} \
            --steps "$STEPS" --batch-size "$BATCH" --lr "$LR" \
            --log-every 10 \
            2>&1 | tee "$OUTDIR/${name}.train.log"
    fi

    # Eval
    EVAL_JSON="$OUTDIR/${name}.eval.json"
    if [ -f "$EVAL_JSON" ]; then
        echo "  $EVAL_JSON exists, skipping eval"
    else
        STATE_PT="${OUT_JSON%.json}.pt"
        $PY scripts/eval_tuned_aqlm.py \
            --base-model "$STUDENT" \
            --tuned-state "$STATE_PT" \
            --datasets wikitext2 --seqlen 2048 \
            --trust-remote-code \
            --out "$EVAL_JSON" 2>&1 | tail -5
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
print('===== Phase 1 Summary (PPL Wiki2, lower is better) =====')
for name, ppl in sorted_items:
    print(f'  {ppl:7.4f}  {name}')
import json
with open('$OUTDIR/summary.json','w') as f:
    json.dump(results, f, indent=2)
print(f'saved → $OUTDIR/summary.json')
"
