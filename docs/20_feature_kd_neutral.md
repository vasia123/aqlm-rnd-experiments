# 20. P1.1 Feature-level KD — Neutral result

## TL;DR

Добавление feature-level KD loss на 4 hidden states (layers 8, 16, 24, 32) поверх reverse-KL logits + hybrid (codebooks+UV r=4) **не улучшает PPL**:
- β=0.5 → PPL 7.7988 (≈ pure logit 7.7989, Δ ≈ 0)
- β=2.0 → PPL 7.8133 (хуже на 0.014; feature заглушает logit signal)

## Что было сделано

1. Расширен `scripts/build_teacher_cache.py`: новый аргумент `--hidden-layers` для выборочного сохранения hidden states (вместо всех 33).
2. Построен `cache/teacher/phi3_mini_fp_hidden` (1.4 GB) — full logits + hidden_states для layers {8, 16, 24, 32}.
3. Написан `scripts/run_joint_feature_kd.py`: joint train с loss = `KL + β · feature_kd_loss(hidden_states)`.
4. Решён dtype-mismatch баг: gradient checkpointing + output_hidden_states требует строго bf16 во всех точках (см. изменения в `kd.py:feature_kd_loss` и `run_joint_feature_kd.py`).
5. Запущены train+eval с β ∈ {0.5, 2.0}.

## Результаты

| Config | β | step 0 loss (kl, feat) | step 49 (kl, feat) | PPL Wiki2 |
|---|---|---|---|---|
| baseline | — | — | — | 7.8241 |
| logit joint r=4 | 0 | (0.45, —) | (0.61, —) | 7.7989 |
| **feature-KD r=4** | **0.5** | (0.45, 0.21) | (0.60, 0.23) | **7.7988** |
| feature-KD r=4 | 2.0 | — | — | 7.8133 |

## Почему feature не помогает

1. **feature loss низкая и почти не меняется** в течение train (~0.2-0.27 на всех 50 шагах). Trainable params (codebooks + UV) не способны существенно сдвинуть hidden states — slabое влияние на промежуточные представления.
2. **logit-level supervision уже включает информацию о hidden states** косвенно через lm_head. На extreme-quant 2-bit feature-supervision избыточна.
3. **β=2.0**: feature-loss начинает конкурировать с logit-loss за оптимизацию codebooks; logit-loss проигрывает и PPL хуже.

## Альтернативные гипотезы (не протестированы)

- **Очень малый β** (0.05-0.1): мог бы дать stable equal к logit-only.
- **Другой metric** (cosine вместо norm_mse): vector-direction supervision вместо magnitude.
- **Только attention output** (одна точка вместо 4): фокус.

Все эти варианты дают expected ≤ ±0.001 PPL по тренду — не приоритет.

## Вывод

Feature-KD на 4060/8GB при reverse-KL temperature=2 — **neutral**. Не вред, но и не помощь.

На RunPod можно повторить с большим batch (более стабильный gradient signal) и feature-metric=`cosine`.

## Артефакты

- `cache/teacher/phi3_mini_fp_hidden/` — кэш с hidden states (1.4 GB)
- `scripts/run_joint_feature_kd.py` — train script
- `results/phase_feature_kd/r4_beta05.eval.json` — PPL=7.7988
- `results/phase_feature_kd/r4_beta20.eval.json` — PPL=7.8133
