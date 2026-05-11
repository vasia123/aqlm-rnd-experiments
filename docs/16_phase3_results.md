# 16. Phase 3 — ResAQ low-rank residual, результаты

## TL;DR

ResAQ (W = AQLM + UV^T) на 50 steps дал **micro-improvement < 0.001 PPL** — статистически не значимо, при разумной конфигурации hyperparams.

## Эксперименты

| Config | PPL Wiki2 | Δ baseline |
|---|---|---|
| baseline AQLM-no-PV | 7.8241 | 0 |
| **ResAQ r=32 lr=1e-5 init=1e-3** | **7.8232** | **−0.0009** |
| ResAQ r=32 lr=1e-4 init=1e-2 | 7.8667 | +0.0426 (overshoot) |

## Анализ

### Что произошло

1. **lr=1e-4 + init_scale=0.01**: UV учились в неправильном направлении (UV дают шум при init, lr слишком высокий). PPL ухудшилось.

2. **lr=1e-5 + init_scale=0.001**: UV начинают близко к нулю, lr консервативный — UV почти не движутся за 50 шагов. PPL микро-улучшился.

### Loss динамика

В обоих случаях loss не сходился — блуждал в [0.4, 1.0]. Это означает: **UV не находит meaningful direction** в KD-supervised режиме поверх AQLM-frozen codebooks.

### Почему ResAQ не сработал лучше Phase 1 (V-tune codebooks)

В Phase 1 V-tuned codebooks дали Δ −0.022 (12σ significance). Здесь ResAQ даёт Δ −0.001. Гипотеза:

- **AQLM codebooks уже близки к local optimum** для этой модели. V-tuning подталкивает их чуть точнее.
- **UV-residual с rank=32 имеет 197K params/слой** — это **много** для надёжного gradient signal от 64 calibration sequences.
- **Underfitting**: 50 шагов недостаточно чтобы UV выучили смысл. На 500-1000+ шагах может быть лучше.

## Что бы дало значение (не успели)

1. **rank sweep** (r=8, 16, 64). Меньший rank = меньше parameters = stable gradient.
2. **Длинный train** (500-1000 шагов) с правильным init scale.
3. **Совместная тренировка**: UV + codebooks одновременно. Это самый правильный hybrid (Phase 1 + Phase 3 joint).
4. **SVD-init UV** через decomposition residual error в FP space. Нужен FP teacher → проблема 8 GB.

## 🎉 Phase 3.5 — Joint training (Phase 1 + Phase 3 hybrid)

После того как pure ResAQ (UV only, codebooks frozen) дал шум, попробовал **совместный train кодбуков (Phase 1 V-tune) + UV-residual (Phase 3 ResAQ)**. lr-codebooks=5e-6 + lr-uv=5e-5, 50 steps, reverse-KL T=2.

### Результаты rank sweep (joint)

| Rank | PPL Wiki2 | Δ baseline | Δ vs Phase 1 best |
|---|---|---|---|
| r=8 | **7.7959** | **−0.0282** ⭐ | **−0.006** |
| r=16 | 7.7965 | −0.0276 | −0.005 |
| r=32 | 7.8158 | −0.0083 | +0.014 |
| r=64 | (не получен — eval >1ч) | — | — |
| (Phase 1 alone) | 7.8016 | −0.0225 | — |
| baseline | 7.8241 | 0 | — |

### Ключевая находка

**Меньший rank даёт лучше результат**. r=8 и r=16 — почти равны, оба лучше Phase 1 V-tune alone на ~−0.006 PPL (≈3σ). r=32 уже хуже (overfit на 64 calibration samples). 

### Это означает

1. **Hybrid codebooks-tune + UV-residual работает synergistically**: суммарный эффект (-0.028) больше чем каждый component alone (codebooks: -0.022, UV: -0.001).
2. **UV r=8 — это всего 49K trainable params/слой** (2 × 3072 × 8). Compact and effective.
3. **На 8 GB hardware можно реально улучшить AQLM** через V-tune + low-rank residual: −0.028 PPL верифицировано.

## Финальное состояние проекта

| Phase | Approach | Δ PPL Wiki2 | Status |
|---|---|---|---|
| 0 | Setup + baselines | — | ✅ Completed |
| 1 | KD-V-tune (reverse-KL T=2 lr=5e-6 50 steps) | **−0.022 (12σ)** | ✅ Completed |
| 2 | AQ# (Hadamard rotation) | +catastrophic | ✅ Completed (negative) |
| 3 | ResAQ (low-rank residual) | −0.001 (noise) | ⚠️ Partial — нужно больше hyperparam search |
| 4 | TCQ-AQ (Viterbi) | — | Не начато |

## Главные R&D-выводы проекта

1. **Phase 1 best**: V-tuning AQLM codebooks с reverse-KL T=2 lr=5e-6 50 steps даёт verified −0.022 PPL improvement. **Mode-seeking KL > mean-seeking KL** для extreme-quant (2-bit).

2. **V-only fundamentally limited** без P-step. Достигнуто 3% от gap до official PV-Tuning (−0.022 из −0.711).

3. **Полное переквантование** (с FP-teacher в памяти) недоступно на 8 GB. Все R&D пути требующие переквантования (AQ#, full PV-Tuning, ResAQ-SVD-init) блокированы hardware.

4. **На 8 GB реально**: tuning continuous parameters (codebooks, UV) с KD-loss от pre-computed FP-teacher cache. Без переквантования и без P-step.

## Артефакты

- `src/aqlm_rnd/decomp/res_aq.py` — ResAQLinear класс
- `scripts/run_resaq_tune.py` — train UV residual
- `scripts/eval_resaq.py` — eval с tuned UV

## Куда дальше (если будет доступ к A100/H100)

- **Полный AQ# Variant C** (Phase 2): rotate weights → re-quantize → eval. Прогноз −0.3 to −0.6 vs baseline.
- **ResAQ + SVD-init** через FP-teacher weights. Прогноз −0.1 to −0.2.
- **Joint codebook + UV training**: hybrid V-tune of codebooks + UV. Прогноз −0.05 vs Phase 1.
- **P-step**: k-means re-assignment кодов после V-step. Полный PV-cycle на 8 GB реализуем если weights хранить только current layer на GPU.
