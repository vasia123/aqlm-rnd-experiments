# AQLM — R&D-исследование

Подборка материалов по алгоритму **AQLM (Additive Quantization for Language Models)** и его расширению **PV-Tuning** — для исследователя, который собирается улучшать метод.

## Рекомендованный порядок чтения

1. **`00_overview.md`** — что такое AQLM, кто авторы, ключевые цифры, ссылки на основные публикации (arXiv 2401.06118, ICML 2024) и репозиторий (github.com/Vahe1994/AQLM). Начните отсюда, если незнакомы с темой.

2. **`01_algorithm.md`** — техническое ядро: формулы аддитивной декомпозиции, постановка input-aware MSE, трёхфазная оптимизация (beam search → codebook update → block fine-tune), гиперпараметры (M, B, g), концептуальное сравнение с GPTQ/QuIP#/SpQR/SqueezeLLM/QTIP/VPTQ. Главный документ для понимания внутренностей.

3. **`02_results_benchmarks.md`** — таблицы перплексий (Wiki2/C4) и zero-shot accuracy для Llama-2 7B/13B/70B, Llama-3, Mixtral. Сравнение AQLM vs QuIP# vs GPTQ vs AQLM+PV. Скорость инференса. Стоимость квантования.

4. **`03_pv_tuning.md`** — расширение PV-Tuning (arXiv 2405.14852, NeurIPS 2024 oral): зачем нужно за рамками STE, P-step / V-step, прирост качества (Llama-2 7B 2-bit: 6.64 → 5.84 PPL), стоимость, совместимость со старым форматом.

5. **`04_implementation.md`** — практика: HuggingFace модели (ISTA-DASLab/*), `pip install aqlm`, требования к GPU, время квантования, рабочие конфигурации ядер (1×16, 2×8, K×8), PEFT/LoRA, типичные подводные камни.

6. **`05_limitations.md`** — где AQLM проигрывает: стоимость квантования (десятки A100-дней), сложность ядер (только Ampere+ NVIDIA), чувствительность к калибровке, отсутствие mixed-precision, MoE-handling, KV-cache compression, нет llama.cpp/ROCm.

7. **`06_research_directions.md`** — **главное для R&D**: ~40 конкретных идей улучшений, сгруппированных по темам (ускорение beam search, альтернативные декомпозиции типа RVQ/TCQ, hardware-aware codebooks, mixed precision, outlier handling, online calibration, применение к KV-cache и активациям, MoE, distillation). В конце — топ-5 быстрых идей.

8. **`07_sources.md`** — все ссылки: arXiv, GitHub, HuggingFace, блоги Yandex/HF, статьи смежных методов (QuIP#, QTIP, VPTQ, HIGGS, CommVQ, LeanQuant, EfficientQAT и др.), документация интеграций (transformers, peft, vllm, TGI).

9. **`08_neighbor_methods.md`** — обзор смежных методов сжатия весов LLM по 6 группам (pruning/sparsity, low-rank/decomposition, distillation, QAT/BitNet, outlier-aware/mixed, свежие 2024–2026: QuIP/QuIP#/QTIP/HIGGS/VPTQ/LeanQuant/GPTAQ и др.). По каждому: суть, формула, SOTA-цифры, плюсы/минусы, ссылки. Сводная таблица PPL на Llama-2 7B Wiki2.

10. **`09_hybrid_map.md`** — **центральный документ нового исследования**: карта 30 гибридов AQLM × {pruning, low-rank, distillation, QAT, outlier-handling, новые VQ}. Для каждого: идея, ожидаемый выигрыш, препятствия, связанные работы, статус (done/partial/whitespace), приоритет S/A/B/C, новизна. Свёртка по темам и шорт-лист S-tier.

11. **`10_top_bets.md`** — **топ-5 ставок** с детальным разбором: TCQ-replace-beam, Hadamard pre-rotation (AQ#), low-rank residual (ResAQ), KD-loss в PV-Tuning (KD-PV), per-expert MoE codebooks. По каждой — мат. постановка, минимальный экспериментальный план, связанные публикации, риски, обоснование выбора.

12. **`11_implementation_order.md`** — порядок реализации S-tier ставок с сортировкой по затратам и зависимостями. KD-PV → AQ# → ResAQ → TCQ-AQ → MoE-AQ.

13. **`12_correction_pv_kd.md`** — критическая R&D-коррекция: upstream PV-Tuning уже использует reverse-KL distillation (не MSE). Перечитанная whitespace-постановка для Phase 1.

14. **`13_phase1_results.md`** — **результаты Phase 1** (KD-V-tune): verified improvement **−0.022 PPL Wiki2 (12σ)** через reverse-KL T=2 lr=5e-6 50 steps. Полная таблица всех v1–v5 sweeps. Главный success-результат сессии.

15. **`14_phase2_plan.md`** — план Phase 2 (AQ# Hadamard rotation) с тремя вариантами реализации на разном hardware.

16. **`15_phase2_results.md`** — **результаты Phase 2**: AQ# non-recoverable через post-hoc rotation на 8 GB. Variant A — catastrophic. Variant B (V-tune compensation) — sublinear convergence, не сходится.

17. **`16_phase3_results.md`** — **результаты Phase 3** (ResAQ): Δ −0.001 PPL — в шуме. Hyperparam search не дошёл до жизнеспособной конфигурации.

18. **`17_session_summary.md`** — **итоговый отчёт автономной сессии**: что было сделано за ночь, главные R&D-находки, числа, артефакты, recommendations для будущих сессий.

## Краткие выводы

- **AQLM — реальный прорыв** в 2-битном режиме: первый Pareto-оптимальный метод <3 бит/параметр, разрыв с QuIP# по PPL значительный (Llama-2 7B: 6.64 vs 8.22).
- **PV-Tuning довёл планку ещё ниже**: 2-битная Llama-2 70B сравнима по качеству с FP16 13B при размере 16 GB.
- **Цена** — десятки A100-дней на квантование 70B и ограниченная hardware-поддержка. Это останавливает массовое adoption.
- **Самые перспективные направления для улучшения** (см. `06_research_directions.md`):
  1. Гибрид RVQ-init + AQLM-refine (×5–10 быстрее квантование).
  2. Hadamard pre-rotation в стиле QuIP# поверх AQLM.
  3. Mixed-precision M/B per-layer / per-channel.
  4. Расширение на KV-cache (CommVQ-like, но с полными AQ-кодбуками).
  5. MoE-aware: per-expert codebooks для Mixtral / DeepSeek-MoE / Llama-4.

- **Top-5 ставок из расширенного исследования** (см. `10_top_bets.md`):
  1. **TCQ-AQ** — заменить beam search на Viterbi через trellis-coded codes.
  2. **AQ#** — Hadamard pre-rotation + AQLM-learnable codebook.
  3. **ResAQ** — двухуровневое `W = U V^T (FP16) + AQ_residual`.
  4. **KD-PV** — KD-loss (logits + features) внутри P/V-итераций PV-Tuning.
  5. **MoE-AQ** — shared base codebook + per-expert delta для Mixtral / DeepSeek-MoE / Llama-4.
