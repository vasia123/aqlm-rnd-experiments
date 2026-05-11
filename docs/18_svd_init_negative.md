# 18. P2.1 SVD-init UV — Negative result

## TL;DR

SVD-init UV из top-r SVD на (W_fp − W_aqlm) **ломает модель катастрофически**:
PPL Wiki2 = 37.66 vs baseline 7.82, vs hybrid joint best 7.79.

## Эксперимент

Конфиг: Phi-3-mini-AQLM-1x16, rank=4, lr-cb=5e-6 lr-uv=5e-5, 50 steps, reverse-KL T=2 seed=42.

Pipeline:
1. Загружаем AQLM-квантованную модель.
2. Wrap в ResAQLinear (U,V инициализированы как random × 1e-3).
3. Загружаем FP-teacher (microsoft/Phi-3-mini-4k-instruct) на CPU в bf16.
4. Для каждого слоя:
   - residual = W_fp − dequantize(AQLM)
   - U,S,V = SVD(residual)
   - U_init = U[:, :r] · sqrt(S[:r])
   - V_init = sqrt(S[:r]).unsqueeze(1) · V_t[:r, :]
5. 50 joint V-steps (codebooks + UV).
6. Eval.

## Результаты

| Метрика | Значение |
|---|---|
| step 0 loss (после SVD-init, до train) | **7.45** (vs ~0.5 при random init!) |
| step 49 loss | 2.75 |
| PPL Wiki2 | **37.66** |

**Loss start 7.45** — модель **сразу после SVD-init гораздо хуже работает функционально**, чем стоковая AQLM, несмотря на то что в Frobenius норме W ≈ W_fp.

## Почему

1. **AQLM использует Hessian-aware квантование**. Codebooks оптимизированы под:
   `min ‖(W − W_quant) X‖²` где X = активации,
   а НЕ `min ‖W − W_quant‖²` (Frobenius).
   AQLM специально оставляет error в направлениях, где активации слабые.

2. **Top-r SVD residual = top-r Frobenius directions of error**. Эти направления — те самые, где AQLM сознательно оставил error (low activation magnitude), а НЕ те, где error важен (high activation).

3. **UV добавляет signal в "low-activation directions"**. На train это noise/overfitting, на test распространяется через активации непредсказуемо. SV ~50 (для qkv_proj) даёт амплитуду √50 ≈ 7 — это huge perturbation.

4. **AQLM codebooks были тренированы для конкретного W_aqlm**, не для (W_aqlm + UV_residual). Совместный train пытается восстановить, но за 50 шагов не успевает выгрести из "Hessian-неоптимального" basin.

## Почему наш random-init работает

Random × 1e-3 → UV ≈ 0 → forward pass идентичен оригинальному AQLM. Постепенно UV учат **функциональный** residual (через reverse-KL), а не Frobenius residual. UV в итоге **не аппроксимирует W_fp − W_aqlm** — UV аппроксимирует "функционально-важную" компоненту missing мощности.

## Что бы могло сработать

1. **Hessian-aware SVD**: weight residual by activation covariance.
   `H = X X^T / N`, `Sqrt(H) · residual` → SVD → подходящая основа.
   Требует prefill activations для каждого слоя — heavy на 8GB (но возможно через CPU offload activations per-layer).

2. **Многошагый train с малым lr-uv**: возможно SVD-init с lr-uv=1e-6 (вместо 5e-5) даст эволюцию из "Hessian-bad" в "Hessian-good" basin.

3. **Maliciously малый init scale**: `UV_init = SVD-init × 0.01`. Это compromise random vs SVD, но при таком масштабе теряется большинство signal от SVD.

Все три варианта **не приоритетные** на нашем оборудовании.

## Вывод

**SVD-init UV полностью противоречит дизайну AQLM**: Frob-optimal init разрушает Hessian-optimal codebooks. На 8 ГБ Hessian-aware вариант не реализуем.

Random × 1e-3 + joint train — **правильный путь**. SVD-init не приоритет, документирован как negative.

## Артефакты

- `src/aqlm_rnd/decomp/svd_init.py` — SVD-init implementation (working, но функционально вредит)
- `scripts/run_joint_svd_init.py` — entry point
- `results/phase3_svd_init/joint_r4_svd.eval.json` — PPL=37.66
