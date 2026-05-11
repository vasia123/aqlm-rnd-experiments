# 19. P1.3 P-step Frobenius — Negative result

## TL;DR

Pure Frobenius P-step (re-assignment кодов через `argmin_k ‖scale·cb[k] − W_fp‖²`) **ломает функциональное качество** так же как SVD-init UV:
- 2-layer smoke: PPL Wiki2 = 7.93 vs baseline 7.82 (Δ=+0.11). Изменено 99.5% кодов всего двух слоёв.
- Полный V+P cycle (V=50 → P-all-128 → V=50) запущен и убит после 55 мин ожидания — не успел сохранить результат; expected PPL ≫ baseline.

## Почему

Та же причина что и SVD-init (см. `docs/18_svd_init_negative.md`):

1. **AQLM использует Hessian-aware квантование**: codebooks/codes минимизируют `‖(W − W_quant) X‖²` где X = layer-input activations.
2. **Frob P-step ‖scale·cb[k] − W_fp‖²** = X=I assumption. Game-theoretically переключает codes на frob-оптимум, "терря" Hessian-оптимум.
3. **Smoke evidence**: 2 changed модуля → +0.11 PPL. 128 changed модулей → катастрофа.

В отличие от SVD-init (additive UV), P-step constrained к существующим codebook entries — но codebooks-то оптимизированы для AQLM codes, не для frob-best codes. Конфликт тот же.

## Что нужно для рабочего P-step

PV-Tuning paper использует **layer-wise activation-aware target**:
- Запустить calibration-prefill через каждый layer
- Сохранить input activation matrix X на этом layer (TxN matrix, T=tokens, N=in_features)
- Target = solve `min_W ‖f_fp(X) − f_quant(W, X)‖²` => Hessian-weighted normal equations
- Reassign codes к этому Hessian-weighted target

**На 8 ГБ это блокировано**:
- N=3072, T=64×256=16384 → 50 MB на матрицу X (per layer, fp32)
- 128 layers × 50 MB = 6.4 GB только activation caches
- Плюс sufficient FP teacher (~3.7 GB) для prefill
- Плюс сама модель (~1.5 GB)
- = 11+ GB — не помещается

## Решение: P-step нужно отложить до RunPod (A100)

На A100 80GB всё это легко помещается. На 4060 8GB — нет.

## Альтернативно: gradient-guided P-step (не реализован)

Idea: вместо `target = W_fp`, использовать `target = W_aq − η·∂L_KD/∂W` где ∂L/∂W получаем backprop через KD-loss. Это implicitly включает Hessian (gradient = X^T · output_error). Не успели реализовать.

## Вывод

- Frobenius P-step **проверенно негативен** (analytical reasoning + 2-layer smoke).
- Hessian-aware P-step **блокирован 8GB hardware**.
- Перенос: P-step должен быть приоритетной задачей на RunPod-A100 фазе.

## Артефакты

- `src/aqlm_rnd/quant/p_step.py` — рабочая Frobenius P-step реализация (на A100 можно расширить Hessian-weighting)
- `src/aqlm_rnd/quant/fp_teacher.py` — CPU-offload FP teacher loader (reuse для других экспериментов)
- `scripts/run_p_step_only.py` — smoke entry point
- `scripts/run_pv_cycle.py` — V+P cycle runner (incomplete — kill'нут на P-фазе)
- `results/p_step/smoke_2layers.eval.json` — PPL=7.93 на 2 слоях
