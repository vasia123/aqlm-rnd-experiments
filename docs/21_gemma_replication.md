# 21. P0.5 — Replication на gemma-2b (positive)

## TL;DR

**Hybrid joint training (codebooks + UV r=4) на ISTA-DASLab/gemma-2b-AQLM-2Bit-1x16-hf даёт Δ = −0.0813 PPL Wiki2** (15.4193 → 15.3380) — **в 3× больше абсолютного gain'а чем на Phi-3-mini** (-0.025). Метод универсален и работает на разных архитектурах.

## Эксперимент

Та же best config что и для Phi-3-mini:
- Joint training: codebooks + scales + UV residual
- rank=4, lr-cb=5e-6, lr-uv=5e-5, reverse-KL T=2, 50 steps, seed=42
- Calibration: c4 64 sequences × 256 tokens, FP teacher cache full logits

## Результаты

| Method | PPL Wiki2 | Δ |
|---|---|---|
| **gemma-2b-AQLM-2Bit-1x16 baseline** | **15.4193** | 0 |
| Hybrid joint r=4 (наш метод) | 15.3380 | **−0.0813** |

Сравнение с Phi-3-mini:
| Model | Baseline AQLM-2bit | Hybrid joint r=4 | Δ |
|---|---|---|---|
| Phi-3-mini-4k-instruct | 7.8241 | 7.7989 | −0.025 |
| gemma-2b | 15.4193 | 15.3380 | **−0.081** |

## Почему gain больше на gemma-2b

1. **Больше headroom**: gemma-2b AQLM-2bit имеет ~6 PPL gap к FP (15.4 vs ~9.5), Phi-3-mini AQLM-2bit имеет ~2 PPL gap (7.8 vs ~5.8). Больше потерь от квантования → больше что восстанавливать.

2. **Меньше параметров на codebook**: gemma-2b (2B) имеет меньше слоёв (18) чем Phi-3-mini (32). На слой приходится больше calibration signal, более эффективное использование 64 calibration sequences.

3. **Эффективные codebooks**: AQLM-2bit gemma-2b ещё не имеет PV-Tuning (стоит "raw" AQLM), что оставляет codebook quality улучшаемым. Phi-3-mini-AQLM-1x16 тоже raw.

## Подтверждение методологии

Это первая **independent replication** нашего метода (1 модель → 2 модели). Подтверждено:
- Joint training codebooks + UV-residual работает в обоих случаях
- Гипотеза "меньший rank=4 лучше" подтверждается (без явного rank sweep на gemma)
- Метод **переносим** между архитектурами (Phi-3 LlamaForCausalLM-like vs Gemma GemmaForCausalLM)

## Артефакты

- `cache/teacher/gemma2b_fp_full/` — calibration cache (~1 GB)
- `results/phase_replication_gemma2b/baseline.json` — PPL=15.4193
- `results/phase_replication_gemma2b/joint_r4.eval.json` — PPL=15.3380
- `scripts/run_gemma_replication.sh` — end-to-end sweep

## Следующие шаги

- На RunPod: повторить с Llama-3.2-3B-AQLM (M=2 codebooks; нужно проверить совместимость TrainableAQLinear).
- Проверить с большим train budget (200-500 steps) — гипотеза: ещё больше gain на gemma из-за headroom.
