# 10. Top-5 ставок: детальный разбор

В этом документе — глубокий разбор пяти самых перспективных гибридов из `09_hybrid_map.md` (S-tier). Для каждого: математическая постановка, минимальный экспериментальный план, связанные публикации (с обоснованием, почему они не закрывают вопрос), риски и обоснование выбора.

**Критерии отбора:**
- Whitespace (никто ровно так не делал).
- Большой ожидаемый эффект (≥0.3 PPL на 2-bit Llama-2 7B или ≥10% inference-speedup).
- Реализуемо силами небольшой команды за ≤3 месяца.
- Не блокируется отсутствием закрытых данных/моделей.

---

## Bet #1 — AQLM + Trellis-Coded Quantization (TCQ-AQ)

### Идея

В классическом AQLM назначения кодов `b_{m,g} ∈ {0,…,2^B-1}` ищутся **жадным beam search-ом** по группам g. Это даёт суб-оптимальную дисторсию, особенно при малых codebook-ах. QTIP показал, что **trellis-coded quantization** (TCQ) + Viterbi обеспечивает **exact** ML-решение в `O(2^L T)` для скалярного TCQ.

Гибрид: оставить **обучаемый, data-adaptive codebook AQLM** (с input-aware loss), но **поиск назначений** заменить на TCQ-Viterbi. Codebook делается trellis-совместимым (т.е. `c_k` индексируется парами `(state, transition)`, размер state = `2^L`).

### Математическая постановка

Пусть в AQ-декомпозиции `w_g = Σ_{m=1}^M c_{m, b_{m,g}}`. Запишем как одну скалярную последовательность:

```
b̂ = argmin_{b ∈ B^T}  ||W X - Q(b) X||_F^2
   = argmin_{b}        Σ_t (z_t(b) - x_t)^T H (z_t(b) - x_t)
```

где `B` — алфавит размера `2^L`, `T` — длина развёртки матрицы по группам, `H` — гессиан reconstruction loss (input-aware metric из AQLM).

TCQ-constraint: для каждого перехода `(s_{t-1}, b_t) → s_t` доступно только подмножество кодов. Это даёт trellis. Decoding — Viterbi:
```
V_t(s) = min_{s', b: (s', b) → s} [ V_{t-1}(s') + d(s, b, s'; w, H) ]
```

Codebook обновляется как в AQLM (closed-form по фиксированным `b̂`).

### Минимальный эксперимент

- **Модель.** Llama-2 7B, ConsenedConvert 2-bit (M=2, L=8, или AQ-equivalent ~2 bpp).
- **Baseline.** AQLM stock (PPL Wiki2 6.64); QuIP# (~6.0); QTIP с фиксированным codebook (~5.9).
- **Цель.** Достичь ≤5.85 PPL без PV-tuning (т.е. **только за счёт замены поиска**).
- **Метрика.** PPL Wiki2/C4 + zero-shot avg на ARC/HellaSwag/PIQA/WinoGrande.
- **Дополнительно.** Сравнить (а) скорость квантования: TCQ-encoding vs beam search; (б) совместимость с PV-tuning.

### Связанные публикации и почему они не закрывают вопрос

- **QTIP (arXiv:2406.11235)** — использует TCQ, но codebook **фиксированный**, основан на bitshift trellis-кодах для гауссовых источников. Не получает преимущество AQLM input-aware codebook learning.
- **AQLM (2401.06118)** — beam search, нет TCQ.
- **HIGGS** — data-free, опять же фиксированный grid.

**Gap:** обучаемый data-adaptive AQ-codebook + exact ML-decoding через TCQ — не пробовалось.

### Риски

- Trellis-state space может разорвать `M × K`-структуру AQ. Возможно, лучше работать с M=1 и большим L.
- Viterbi не параллелится по T → может замедлить квантование. Mitigation: batched по rows (`d_out` параллелится).
- Input-aware loss требует Гессе → quadratic edge weights, увеличение state.

### Почему именно это

Прямая улучшающая модификация уже SOTA-метода. Замена приближённой оптимизации на exact — низко-висящий фрукт с теоретическим обоснованием.

---

## Bet #2 — AQLM + Hadamard pre-rotation (AQ#)

### Идея

В QuIP/QuIP# показано: рандомизированный Hadamard-преобразование `H = (1/√d) D · H_d` (где `D` — diagonal sign-matrix, `H_d` — Hadamard) делает weight-distribution incoherent — близкое к sub-Gaussian, без выбросов на отдельных координатах. Это улучшает любую vector-quantization-схему.

Гибрид: **до** AQLM-квантования применяем RHT к каждой матрице `W ← H W H^T` (с компенсацией активаций), обучаем AQ-codebook на rotated W. На inference перед/после линейного слоя — fast Hadamard transform (FHT).

### Математическая постановка

Для каждой weight-matrix `W ∈ R^{d×k}`:
```
W̃ = H_L · W · H_R           (H_L, H_R — RHT соответствующих размеров)
W̃ ≈ AQ(W̃) = Σ_m C_m[B_m]    (стандартный AQLM)
y = (H_L^T · AQ(W̃)) · (H_R · x)
```

`H · x` вычисляется за `O(d log d)` через FFT-подобный алгоритм Sylvester-а. Ключевое: incoherence-проперти `||H W H^T||_∞ ≤ O(√(log d / d))` высокой вероятностью.

### Минимальный эксперимент

- **Модель.** Llama-2 7B, 2-bit AQLM.
- **Baselines.** AQLM (6.64), QuIP# (6.0), AQLM+PV (5.84).
- **Цель.** AQ#-without-PV ≤ 6.1 PPL; AQ#+PV ≤ 5.7 PPL.
- **Дополнительный bench:** outlier-sensitivity — измерить max-deviation на 1% худших столбцов до/после rotation.
- **Сравнить:** RHT vs only-diagonal-D vs without-rotation.

### Связанные публикации и почему не закрывают

- **QuIP# (2402.04396)** — использует RHT, но с **фиксированным E8P-codebook**. Не комбинируется с AQ-codebook learning.
- **SpinQuant (Meta, 2024, arXiv:2405.16406)** — оптимизирует rotation matrix, но для скалярного квантования.
- **HIGGS** — RHT + MSE-grid, без AQ.

**Gap:** RHT + learnable AQ-codebook → не сделано. Авторы AQLM в `06_research_directions.md` сами относят это к топ-5 идеям.

### Риски

- RHT добавляет O(d log d) на каждый matmul → 5–10% latency overhead. Mitigation: fused kernel (QuIP# показал, что можно).
- Calibration (для input-aware loss) должна выполняться на rotated activations → нужно переписать data pipeline.
- Если RHT убирает outliers «насовсем», то adaptive преимущество AQ может уменьшиться (codebook начнёт быть менее distinct от data-free grid). Это — открытый теоретический вопрос.

### Почему именно это

Низкий риск (механика проверена в QuIP#), высокий потенциал (gap с QuIP# по PPL минимален на 7B — лишних 0.6 PPL «лежат» в outlier-зоне). Архитектурно ортогонально другим S-bets → можно комбинировать с #1 или #4.

---

## Bet #3 — AQLM + Low-rank Residual Base (ResAQ)

### Идея

Веса LLM имеют heavy-tail сингулярного спектра: top-k сингулярных направлений (k=64-256) объясняют большую долю L2-нормы. AQLM кодирует **всё** одним и тем же codebook → ресурс расходуется на large-magnitude компоненты, оставшиеся маленьким группам.

Гибрид: `W = U V^T + R`, где `U ∈ R^{d×r}, V ∈ R^{k×r}` хранится в FP16, `R` (residual) квантуется AQLM. Поскольку `R` имеет **меньшую дисперсию и меньший max**, codebook AQ работает в более «концентрированной» геометрии.

### Математическая постановка

Совместная задача:
```
min_{U, V, {C_m}, {B_m}}  ||X^T (U V^T + Σ_m C_m[B_m]) - X^T W||^2
                                                                         + λ · ||U V^T||_F^2  (regularization)
```

Bit-budget: `bpp_total = (r · (d + k) · 16) / (d · k) + bpp_AQ`. Для типичных d=k=4096, r=64: low-rank overhead ≈ 0.5 bpp, итог 2.5 bpp если AQ-часть 2 bpp.

Альтернатива: бесплатный low-rank — обучить `UV^T` как **LoRA-подобный** дотюнинг после AQ (post-quant), что эквивалентно №4, но с фокусом на снижении квантовой ошибки, а не fine-tune-задаче.

### Минимальный эксперимент

- **Модель.** Llama-2 7B и 13B, target 2-bit AQ + r=32 → ~2.3 bpp.
- **Baseline.** AQLM 2 bpp (6.64) и AQLM 2.5 bpp (5.9).
- **Цель.** ResAQ-2.3-bpp ≤ 5.9 PPL → лучше AQLM-2.5 при том же memory.
- **Ablation.** r ∈ {0, 16, 32, 64, 128}; выбор слоёв (только FFN-down / q_proj / all).
- **Joint vs sequential optimization.**

### Связанные публикации и почему не закрывают

- **ResQ (2024)** — mixed-precision + low-rank residual, но базовая часть — INT4 scalar quant.
- **LRQ (2407.11534)** — low-rank weight-scaling, не основной weight.
- **LoftQ (2310.08659)** — LoRA-init via SVD of (W - W_quant), но используется для fine-tune, не для quant-quality.
- **VPTQ residual codebooks** — residual внутри VQ, но не FP16 low-rank.

**Gap:** explicit `W = LowRank_FP16 + AQ_residual` с **совместной** оптимизацией обоих компонентов под input-aware loss — не сделано.

### Риски

- Совместная оптимизация non-convex; нужно warm-start (SVD-init для UV).
- Overhead bpp может «съесть» выигрыш — нужно тщательный bit-budget анализ.
- На некоторых слоях heavy-tail не выражен → low-rank часть бесполезна.

### Почему именно это

Двухуровневое представление — естественная generalization AQLM. Связь с LASER (b.3 в `08`) намекает, что low-rank часть может быть not just compression-trick, а ещё и качественный регуляризатор (отрезание high-frequency noise).

---

## Bet #4 — AQLM + KD-loss в PV-Tuning (KD-PV)

### Идея

PV-Tuning сейчас минимизирует **MSE между квантованной и FP-активациями** поблочно. Это локальная цель — не оптимизирует фактическую model performance.

Замена loss-а: на **KL-дивергенцию между logits полной FP-teacher-модели и полной student-quantized**:
```
L = KL(softmax(z_teacher(x)) || softmax(z_student_quant(x)))
```

Поблочно: можно сохранять teacher-features на выходе каждого блока и тренировать quantized-block-output к ним (feature-level distillation). Альтернатива — sequence-level KD: teacher-generations используются как target.

### Математическая постановка

Расширенная цель PV-Tuning:
```
L_total = α · L_block_MSE + β · L_KD_logits + γ · L_KD_features
L_KD_logits = D_KL(p_T(y|x) || p_S^q(y|x))                 // на calibration
L_KD_features = Σ_l ||f_l^q(x) - f_l^T(x)||^2 / ||f_l^T||^2   // per-block
```

P-step: фиксируем codebooks, обновляем discrete assignments через combinatorial moves под общую loss.
V-step: фиксируем assignments, обновляем codebooks + scales gradient-ом под общую loss.

### Минимальный эксперимент

- **Модель.** Llama-2 7B 2-bit AQLM, baseline PV-Tuning (PPL 5.84).
- **Цель.** ≤5.65 PPL Wiki2; +0.5–1% zero-shot avg; **существенный прирост на reasoning** (MMLU, BBH).
- **Hyperparams.** Tune α/β/γ. Calibration: 1024 sequences C4 + 256 sequences instruct-data.
- **Ablation.** Block-feature-only vs logit-only vs combined.

### Связанные публикации

- **LLM-QAT (2305.17888)** — KD во время QAT, но not on AQ.
- **MiniLLM (2306.08543)** — reverse-KL на full distillation, не quant-recovery.
- **BitNet b1.58 2B 4T** — pretrained + KD-recovery, не AQ-style.
- **EfficientQAT** — KD-feature recovery в E2E-QP.

**Gap:** KD-loss intergated **в PV-Tuning's P/V iteration** для extreme-bit AQ — не реализовано в открытых code-base-ах.

### Риски

- Дороже в 3–5× по compute (full forward teacher + backprop).
- KL может ухудшить локальные MSE на каких-то блоках → нужны explicit safeguards (early-stopping per-block).
- Возможен **mode-collapse** в P-step.

### Почему именно это

Самая дешёвая модификация существующего AQLM pipeline-а, с большим upside на **instruction-tuning quality** — где AQLM сейчас отстаёт.

---

## Bet #5 — Per-expert AQ codebooks для MoE (MoE-AQ)

### Идея

В MoE-моделях (Mixtral 8×7B, DeepSeek-MoE, Llama-4) эксперты специализированы — их weight-distributions могут существенно различаться. Текущие методы (включая AQLM) квантуют каждый expert независимо, но **одним и тем же codebook framework-ом**. Это subop:
- Либо одно codebook на все эксперты → недостаточная expressiveness.
- Либо отдельные на каждого → 8× память на codebooks.

Гибрид: **shared base codebook** `C_base` + **per-expert deltas** `ΔC_e`. На inference используется `C_e = C_base + ΔC_e`. Альтернатива — **routing-aware codebook sharing**: эксперты, активирующиеся вместе, делят codebook.

### Математическая постановка

Для эксперта `e ∈ {1..E}`:
```
W_e ≈ Σ_m (C_base_m + ΔC_e_m)[B_e_m]
```

Bit-budget overhead:
```
bits_per_expert_codebook_delta = (M · K · group_size · 16) / (d_expert · k_expert)
```

Если `ΔC` мало (например, k_delta = K/4), overhead < 0.1 bpp на эксперта. Joint training:
```
L = Σ_e ||W_e X - (C_base + ΔC_e)[B_e] X||^2
```

Routing-aware вариация: gating-statistics определяют, какие пары экспертов делят `ΔC` (cluster по co-activation).

### Минимальный эксперимент

- **Модель.** Mixtral 8×7B (наиболее доступный MoE).
- **Baseline.** AQLM на Mixtral (есть в AQLM-repo). PPL и MMLU.
- **Цель.** При том же bpp — −0.3…−0.5 PPL; либо при тех же PPL — −10% bpp.
- **Ablation.** Shared-base + delta vs full-per-expert vs full-shared.
- **Дополнительно:** behavior на rare experts (которые редко активируются).

### Связанные публикации

- **Mixture-Compressor (ICLR 2025)** — block-wise mixed-precision на MoE.
- **EAC-MoE (ACL 2025)** — expert-selection-aware compressor.
- **AQLM-paper** — упоминает MoE как future work.
- **Awesome-Quantization-Papers / MoE-Quant survey 2025**.

**Gap:** explicit shared-base + per-expert codebook delta для AQLM-стиля additive quantization — не существует. Все известные MoE-quant работы работают со скалярной квантизацией.

### Риски

- Дополнительный hyperparam (k_delta, sharing pattern).
- Inference kernel становится сложнее (нужно on-the-fly складывать `C_base + ΔC_e`).
- Mixtral 8×22B и Llama-4 могут требовать переосмысления — там experts «большие».

### Почему именно это

MoE-модели становятся доминирующими в open-weights (DeepSeek-V3, Llama-4, Mixtral, Qwen-MoE). AQLM пока не имеет **специализированного MoE-handling**. Это и whitespace, и стратегически важно для adoption.

---

## Обоснование выбора этих пяти

1. **Покрытие осей.** Каждый bet — это атака на отдельную ось: TCQ (assignment search), Hadamard (geometry), low-rank (representation), KD (loss), MoE (architecture). Никаких пересечений → можно делать параллельно.

2. **Whitespace.** Ни одна из этих комбинаций не сделана как **integrated end-to-end pipeline** для AQLM. Частичные предшественники есть, но не закрывают вопрос.

3. **Низкий энтрипоинт.** Все 5 можно прототипировать на Llama-2 7B за 1–2 недели каждая. Минимальный квантовый эксперимент — менее 100 A100-часов.

4. **Stratified risk.** Bet #4 (KD-PV) — низкий риск, высокая вероятность success. Bet #1 (TCQ) и #3 (ResAQ) — средний риск, большой upside. Bet #2 (Hadamard) — мало нового, но **позволяет догнать QuIP#-baseline**. Bet #5 (MoE) — продуктовый риск, но необходим для long-term relevance AQLM.

5. **Композируемость.** 
   - #1 + #2 = «лучший возможный 2-bit PTQ»
   - #1 + #3 = «3-уровневое представление: UV + AQ-TCQ»
   - #4 в любой комбинации усиливает прочие
   - #5 ортогонален всем остальным (применяется на уровне архитектуры)

### Что **не вошло** и почему

- **AQLM + SpQR outliers (№1 в matrix)** — отличная идея, но философски противоречит «гомогенному» дизайну AQLM. Авторы явно выбрали не делать sparse-storage. Это **продуктовое** решение, не научное.
- **AQLM + Speculative draft (№19)** — important для inference, но не quantization-research; больше systems-engineering.
- **AQLM + BitNet QAT (№15)** — дорого; требует pretrain budget недоступный академии.
- **AQLM + Matryoshka (№16)** — крутая идея, но нет очевидной целевой группы пользователей.

Все эти направления остаются как «второй эшелон» — стоит начать с пятёрки выше, и затем перетекать в них по мере накопления infrastructure.
