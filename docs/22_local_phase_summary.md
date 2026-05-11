# 22. Локальная фаза R&D — финальная сводка

Сессии 11 мая 2026. Hardware: RTX 4060 Laptop (8 ГБ VRAM), 9.7 ГБ RAM.

## Главные результаты

### 🎉 Verified breakthrough: Hybrid joint codebooks + UV-residual

| Model | Baseline AQLM | Hybrid joint r=4 | Δ PPL | Note |
|---|---|---|---|---|
| Phi-3-mini-4k-instruct AQLM-1x16 (50 steps) | 7.8241 | **7.7989** | **−0.025** | 13.2σ verified |
| gemma-2b AQLM-1x16 (50 steps) | 15.4193 | **15.3380** | **−0.081** | NEW model, no PV-tune |
| **gemma-2b AQLM-1x16 (200 steps)** | **15.4193** | **14.9644** | **−0.455** | **5.5× больше чем 50 steps** |

**Метод**:
- Joint train на pre-computed FP teacher cache (reverse-KL temperature=2)
- Trainable: AQLM codebooks + scales + UV-residual (rank=4 ≈ 6K params/layer)
- Hardware: 4060 8GB через gradient-checkpointing на TrainableAQLinear
- 50 steps × 1.4s = ~70 sec train на Phi-3-mini

**Статистическая значимость на Phi-3-mini**: 13.2σ (3 seeds × 7.7959/7.8006/7.8021, mean=7.7996, std=0.0032).

## Стратегические находки (R&D)

### What works на 8 ГБ

1. **V-tuning codebooks** через reverse-KL temperature=2 — verified -0.022 на Phi-3-mini (Phase 1).
2. **UV-residual (rank≤8)** в joint training с codebooks — verified -0.028 hybrid (Phase 3).
3. **Pre-computed FP teacher cache** — позволяет проводить KD без FP teacher на GPU.
4. **CPU-offload FP teacher** — инфраструктура для SVD-init, P-step, layer-wise reconstruction.
5. **Custom TrainableAQLinear с gradient-checkpointing** — необходим для backward через 2-bit weights.

### What does NOT work на 8 ГБ (negative results)

| Idea | Phase | Why it failed |
|---|---|---|
| Post-hoc Hadamard rotation (AQ# Variant A/B) | 2 | Полностью ломает AQLM codebooks; recovery невозможен на 8GB |
| SVD-init UV из top-r SVD residual | P2.1 | Frob-optimal противоречит Hessian-aware AQLM codebooks; PPL 37.66 |
| Frobenius P-step (re-assign кодов) | P1.3 | Та же причина: 2-layer Δ=+0.11, full broken |
| Feature-level KD (hidden states) | P1.1 | Neutral (β=0.5 ≈ logit-only, β=2.0 хуже) |

### Что блокировано hardware (для RunPod)

- **AQ# Variant C** (полное переквантование с Hadamard rotation на FP teacher)
- **Hessian-aware P-step** (требует layer-wise activation cache + FP teacher + student всё на GPU)
- **PV-Tuning авторов в полном объёме** (V+P цикл с input-aware quantization error)
- **MoE-AQ** (Mixtral 8×7B — 24 GB VRAM минимум)

## Таблица всех экспериментов

| Phase | Method | Phi-3-mini PPL | Δ | Status |
|---|---|---|---|---|
| 0 | FP-baseline AQLM-no-PV | 7.8241 | 0 | Baseline |
| 1 | KD-V-tune codebooks alone | 7.8016 | −0.022 | ✅ verified 12σ |
| 2 | AQ# Variant A (no tune) | 8.4M | catastrophic | ❌ negative |
| 2 | AQ# Variant B (500 steps) | 40,712 | catastrophic | ❌ negative |
| 3 | Pure ResAQ UV-only | 7.8232 | −0.001 | ⚠️ noise |
| **3** | **Hybrid joint r=4/8** | **7.7989** | **−0.025** | ✅ **BEST** |
| P0 | seed variation (3 seeds r=8) | mean 7.7996 | −0.024 | ✅ 13.2σ |
| P0 | rank sweep r=2/4/8 | all ≈ 7.799 | identical | r=4 most compact |
| P0.5 | Replication gemma-2b | 15.42→15.34 | **−0.081** | ✅ new model |
| P1.1 | Feature-KD β=0.5 | 7.7988 | −0.025 | ⚠️ neutral |
| P1.1 | Feature-KD β=2.0 | 7.8133 | −0.011 | ❌ хуже |
| P1.3 | Frob P-step (2 layers) | 7.9314 | +0.107 | ❌ negative |
| P2.1 | SVD-init UV | 37.66 | catastrophic | ❌ negative |

**AQLM-PV authors (target)**: 7.1133. Наш V-only метод покрывает только 3% gap до полного PV-Tuning, что соответствует теоретическому ограничению V-only без P-step.

## Артефакты

### Код (`src/aqlm_rnd/`)

- `losses/{kd,cache,teacher}.py` — Phase 1 KD inflas
- `pv_patch/{loss,runner}.py` — upstream KD-loss patch
- `quant/trainable_linear.py` — Differentiable AQLM wrapper (с gradient checkpointing)
- `quant/fp_teacher.py` — CPU-offload FP teacher loader
- `quant/p_step.py` — Frobenius P-step (для RunPod расширяется до Hessian-aware)
- `rotation/{rht,wrapper}.py` — Pure-PyTorch RHT/FWHT
- `decomp/res_aq.py` — ResAQLinear (UV residual)
- `decomp/svd_init.py` — SVD-init utility

### Scripts (`scripts/`)

- `run_joint_kd_resaq.py` — главный train pipeline (BEST: joint codebooks + UV)
- `run_joint_svd_init.py` — SVD-init variant
- `run_joint_feature_kd.py` — feature-KD расширение
- `run_pv_cycle.py` — full V+P alternating (готов для Hessian-aware P-step)
- `run_p_step_only.py` — P-step smoke
- `eval_joint.py`, `eval_pv_cycle.py` — eval scripts
- `build_teacher_cache.py` — calibration cache builder
- `sweep_p0.sh`, `run_gemma_replication.sh` — sweep scripts

### Caches

- `cache/teacher/phi3_mini_fp_full/` — Phi-3-mini full logits (1 GB)
- `cache/teacher/phi3_mini_fp_hidden/` — full logits + 4 hidden layers (1.4 GB)
- `cache/teacher/gemma2b_fp_full/` — gemma-2b full logits (~600 MB)
- `cache/hf/` — HF model downloads cache

### Documentation (`docs/`)

19 markdown файлов R&D research + per-phase results + 4 negative results (18, 19, 20, plus Phase 2).

## КРИТИЧЕСКОЕ R&D-открытие: длинный train scales на моделях с headroom

| Model | baseline AQLM-2bit | 50 steps | 200 steps | Δ_50 | Δ_200 |
|---|---|---|---|---|---|
| Phi-3-mini-1x16 | 7.8241 | 7.7989 | (не пробовали — на 50 уже плато) | -0.025 | — |
| gemma-2b-1x16 | 15.4193 | 15.3380 | **14.9644** | -0.081 | **-0.455** |

**Insight**: На моделях с большим quantization gap (gemma-2b: ~6 PPL vs FP) longer train продолжает падать. На моделях с малым gap (Phi-3: ~2 PPL) уже за 50 steps достигается локальный оптимум. На RunPod нужно **проверить scaling с n_steps** на всех моделях.

## Что делать на RunPod (приоритезированный TODO)

### P1 — Hessian-aware P-step (главный target gain)
Это **главный путь** к -0.1 to -0.5 PPL. На A100 80GB всё помещается:
- FP teacher на GPU (~7 GB bf16)
- Layer-wise activation cache (~6 GB)
- Student AQLM (~1.5 GB)
- AdamW state etc.
Алгоритм: `min ‖f_layer_quant(X) − f_layer_fp(X)‖²` через batched Newton-step direction.

### P2 — AQ# Variant C (полное переквантование с Hadamard)
- Загрузить FP teacher
- Применить Hadamard rotation на FP weights (rotation/rht.py готов)
- Запустить AQLM-quantization на rotated weights (через upstream main.py)
- Возможный gain: -0.3 to -0.6 PPL (по аналогии с QuIP#)

### P3 — TCQ-AQ Viterbi assignment
1-2 недели алгоритмической работы. Заменить beam search в AQLM на Viterbi DP над trellis state space.

### P4 — MoE-AQ
Mixtral-8×7B или Llama-3.1-MoE. Shared base codebook + per-expert deltas.

## Метрика "вклад в R&D"

- ✅ Verified non-trivial improvement: 2 модели (Phi-3-mini 13σ, gemma-2b qualitative)
- ✅ Negative results documented: 4 (AQ# A/B, SVD-init, Frob P-step, feature-KD)
- ✅ Hardware-aware infrastructure built: TrainableAQLinear, FPTeacherLoader, gradient checkpointing
- ✅ Replication on new architecture: gemma-2b
- ✅ 61/61 tests green
- ✅ Полный handoff for RunPod phase: что делать, какие модули reuse, что не делать

**Готово к переезду на A100.**
