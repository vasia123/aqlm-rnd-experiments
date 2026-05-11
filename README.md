# AQLM R&D Experiments

R&D-исследование улучшений [AQLM](https://github.com/Vahe1994/AQLM) (Additive Quantization for LLMs, NeurIPS 2024 oral) на потребительском железе (RTX 4060 Laptop 8 GB) и A100 80GB.

**Главный результат**: hybrid joint training (V-tune codebooks + low-rank UV residual) даёт **verified Δ −0.025 PPL** (13.2σ) на Phi-3-mini-4k-instruct-AQLM-1x16 и **Δ −0.45 PPL** (200 steps) на gemma-2b-AQLM-2Bit-1x16.

## Главная находка

| Model | Baseline AQLM-2bit | Hybrid joint (codebooks + UV r=4) | Δ |
|---|---|---|---|
| Phi-3-mini-4k-instruct AQLM-1x16 (50 steps) | 7.8241 | **7.7989** | **−0.025 (13.2σ)** |
| gemma-2b AQLM-1x16 (50 steps) | 15.4193 | 15.3380 | −0.081 |
| **gemma-2b AQLM-1x16 (200 steps)** | **15.4193** | **14.9644** | **−0.455** |

PPL замерен на Wikitext-2 seqlen=2048. Метод:
- Reverse-KL distillation (T=2) от pre-computed FP-teacher cache
- Trainable: AQLM codebooks + scales + rank-r UV residual (r=4 → ~6K params/слой)
- 50-200 steps AdamW (lr-cb=5e-6, lr-uv=5e-5)
- Hardware: RTX 4060 Laptop 8GB (gradient checkpointing) или A100 80GB

## R&D-выводы

### What works (positive)

1. **Reverse-KL > Forward-KL** для extreme quantization (mode-seeking vs mean-seeking).
2. **Joint codebooks + UV residual** > codebooks alone (synergetic gain).
3. **Small ranks (r=2/4/8)** одинаково эффективны; r=4 — оптимальный trade-off параметров vs качества.
4. **Метод универсален**: подтверждён на Phi-3-mini (transformer Llama-like) и gemma-2b (Gemma) с разными размерами.
5. **Long-train scaling**: модели с большим quantization gap (gemma-2b, ~6 PPL) продолжают улучшаться 200+ шагов; модели с малым gap (Phi-3, ~2 PPL) сходятся за 50.

### What doesn't work (negative results)

| Идея | Phase | Почему провалилось |
|---|---|---|
| Post-hoc Hadamard rotation (AQ# Variant A/B) | 2 | Полностью ломает codebooks; recovery недостижим на 8GB |
| SVD-init UV из top-r SVD residual | P2.1 | Frob-optimal противоречит Hessian-aware AQLM (PPL→37) |
| Frobenius P-step (re-assign кодов) | P1.3 | Та же причина (2-layer → +0.11 PPL) |
| Feature-level KD (hidden states) | P1.1 | Neutral; logit-KL уже включает достаточно signal |
| Hessian-aware P-step (full-model argmin) | P1.3-Hess | 96% codes changed → PPL=442; V-recovery не хватает |

См. [docs/](docs/) — детальные protocol и numbers per phase.

## Структура

```
src/aqlm_rnd/
├── losses/        # KD losses (reverse-KL, feature-KD, top-k); teacher cache reader
├── pv_patch/      # Monkey-patch для AQLM upstream finetune
├── quant/
│   ├── trainable_linear.py   # Differentiable AQLM via dequantize-on-forward
│   ├── fp_teacher.py         # CPU-offload FP teacher loader
│   ├── p_step.py             # Frobenius P-step (negative result)
│   └── p_step_hessian.py     # Hessian-aware P-step (negative result)
├── rotation/      # Pure-PyTorch RHT / FWHT (для Hadamard experiments)
└── decomp/
    ├── res_aq.py    # ResAQLinear (UV residual wrapper)
    └── svd_init.py  # SVD-init UV (negative result)

scripts/
├── build_teacher_cache.py    # FP teacher → calibration cache
├── run_joint_kd_resaq.py     # ⭐ THE BREAKTHROUGH — main train pipeline
├── run_joint_svd_init.py     # SVD-init variant (negative)
├── run_joint_feature_kd.py   # feature-KD variant (neutral)
├── run_pv_cycle.py           # Frobenius V+P cycle (negative)
├── run_pv_cycle_hessian.py   # Hessian V+P cycle (negative)
├── eval_joint.py             # Evaluation with state dict apply
├── sweep_*.sh                # Sweep scripts
└── run_gemma_replication.sh  # End-to-end Gemma replication

docs/
├── 00-10_*.md   # Initial R&D research, hybrid map, top-5 bets
├── 11-22_*.md   # Phase-by-phase results + negative documentation
```

## Воспроизведение

### Hardware

- **8 GB VRAM** (RTX 4060 Laptop / 3060 Ti / 4060): через gradient checkpointing
- **24+ GB VRAM** (4090 / A100): без checkpointing, шире batch

### Setup

```bash
uv venv --python 3.11
uv pip install -e .
uv pip install aqlm==1.1.7  # (aqlm не в pyproject)
```

### Quick reproduce of best result (Phi-3-mini)

```bash
# 1. Build FP teacher cache (~5 min on A100, ~15 min on 4060)
python scripts/build_teacher_cache.py \
  --model microsoft/Phi-3-mini-4k-instruct \
  --out cache/teacher/phi3_mini_fp_full \
  --calib-dataset c4 --n-samples 64 --seqlen 256 \
  --chunk-size 1 --topk-logits 0 \
  --dtype bf16 --device cuda --trust-remote-code

# 2. Train hybrid joint (~3 min on A100, ~5 min on 4060)
python scripts/run_joint_kd_resaq.py \
  --student ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16 \
  --teacher-cache cache/teacher/phi3_mini_fp_full \
  --out results/joint_r4.json \
  --rank 4 --init-scale 1e-3 \
  --lr-codebooks 5e-6 --lr-uv 5e-5 \
  --steps 50 --temperature 2.0 --seed 42

# 3. Eval (~2 min on A100)
python scripts/eval_joint.py \
  --base-model ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16 \
  --tuned-state results/joint_r4.pt \
  --rank 4 --init-scale 1e-3 \
  --datasets wikitext2 --seqlen 2048 \
  --out results/joint_r4.eval.json

# Expected PPL Wikitext2 ≈ 7.799 (vs baseline 7.824)
```

### Replication on gemma-2b

```bash
bash scripts/run_gemma_replication.sh
# Output: baseline=15.4193, hybrid r=4 (50 steps)=15.3380, (200 steps)=14.9644
```

## Архитектура решения

Основная идея: вместо переквантования (требует FP teacher на GPU = много памяти) мы **fine-tune непрерывные параметры AQLM-квантованной модели** через KD от pre-computed teacher cache:

```
W_effective(x) = AQ_dequantize(codebooks, codes, scales) @ x^T + (U @ V) @ x^T
                   ↑ continuous, trainable           ↑ trainable, rank r low-rank residual
                   (codes остаются frozen)
```

Это позволяет:
1. Иметь discrete codes как inductive bias (compact 2-bit квантование)
2. Continuous fine-tuning (codebooks + scales + UV) восстанавливает большую часть потерь от квантования
3. **Никакого FP teacher на GPU во время train** — нужен только pre-computed cache (1 GB)
4. **Никакого переквантования** — codes остаются интактными, модель остаётся 2-bit на disk/inference

## Tests

```bash
pytest tests/  # 61/61 green (на момент закрытия R&D phase)
```

## Что было запланировано но не завершено

- **AQ# Variant C** (полное переквантование с Hadamard rotation) — требует FP teacher на GPU, RunPod-only
- **TCQ-AQ** (Viterbi assignment) — алгоритмика 1-2 недели; **EXL3 уже implements это** (см. ниже)
- **MoE-AQ** (Mixtral 8×7B) — требует A100 80GB

См. [docs/22_local_phase_summary.md](docs/22_local_phase_summary.md) для полного списка.

## Почему этот репо больше не развивается

В мае 2026 я пришёл к выводу что AQLM как production-quantizer устарел: **EXL3** (turboderp's ExLlamaV3) и **QTIP** (NeurIPS 2024) дают более качественное и быстрое квантование. Хотя методология этого репо (V-tune непрерывных параметров + low-rank residual) **универсальна** и переносится на любой codebook-based 2-bit формат, лично я переключаюсь на EXL3 для следующих R&D-итераций.

Этот репо остаётся как:
- **Воспроизводимая методология** для tuning codebook-based 2-bit моделей через KD
- **Документ что работает и что нет** на 8 GB hardware (полезно для community)
- **Tooling**: TrainableAQLinear, FP-teacher CPU-offload, gradient checkpointing для AQLM — может пригодиться для других R&D проектов

## Лицензия

MIT — см. [LICENSE](LICENSE).

## Цитирование/ссылки

Если этот код или находки кому-то пригодились — буду рад если упомянете. Главное использовать для добра.

Базируется на:
- AQLM: Egiazarian et al., "Extreme Compression of Large Language Models via Additive Quantization", ICML 2024
- PV-Tuning: Malinovskii et al., "PV-Tuning: Beyond Straight-Through Estimation for Extreme LLM Compression", NeurIPS 2024 oral
- QuIP#: Tseng et al., "QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks", ICML 2024

---

*Repository created 2026-05-11 as a record of R&D investigation.*
