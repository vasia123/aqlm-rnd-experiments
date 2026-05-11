# 08. Смежные методы сжатия весов LLM

Документ — обзор «соседних» методов компрессии больших языковых моделей, на фоне которых стоит AQLM. По каждому методу: суть, ключевая формула/идея, SOTA-цифры, сильные/слабые стороны и источники. Используется в `09_hybrid_map.md` для построения карты гибридов.

Все цифры приведены по оригинальным статьям и официальным репозиториям; контекстные оценки взяты по сравнительным бенчмаркам в QuIP# / AQLM / QTIP / HIGGS.

---

## A. Pruning / sparsity

### A.1 SparseGPT (Frantar & Alistarh, ICML 2023)

**Суть.** One-shot pruning для GPT-моделей через приближённое решение задачи послойной реконструкции с обновлением весов. По сути — расширение OBS / OBQ на масштаб LLM: для каждой колонки последовательно вычисляется маска (top-k по `w_i^2 / [H^{-1}]_{ii}`) и обновляются оставшиеся веса через инверсию подматрицы Гессе.

**Формула.** Минимизируется `||W X - W_q X||_F^2`. Для столбца j:
```
m_j = argmin_{m ∈ {0,1}^d, ||m||=k}  Σ_i (1-m_i) · w_{ij}^2 / [H^{-1}]_{jj,ii}
δ w = -[H^{-1}]_{-,F} · w_F / [H^{-1}]_{F,F}   (обновление непрунутых)
```

**Цифры.** 50% unstructured / 2:4 / 4:8 sparsity на OPT-175B и BLOOM-176B за <4.5 часов. До 60% sparsity с pretty-much нулевой просадкой PPL на 175B. На LLaMA-2 7B 50% unstructured даёт ~+0.4 PPL на Wiki2.

**+ / −.** Сильно: совместим с квантованием (4-bit GPTQ + 50% sparse), масштабируется на 175B. Слабо: 2:4-режим требует поддержки в железе (Ampere SparseTensorCores), unstructured без поддержки даёт мало real-world ускорения.

**Ссылки.** arXiv:2301.00774, https://github.com/IST-DASLab/sparsegpt

### A.2 Wanda (Sun, Liu, Bair, Kolter, 2023; ICLR 2024)

**Суть.** Самый простой подход: prune by `|w_{ij}| · ||x_j||_2` без апдейта весов и без Гессианы. На-уровне выхода (per-output) выбирается top-k таких произведений.

**Формула.** `S_{ij} = |W_{ij}| · ||X_j||_2`, маска — top-k по строке.

**Цифры.** На LLaMA-7B 50% unstructured: PPL Wiki2 5.68 → 7.26 (Wanda) vs 7.22 (SparseGPT). Pruning без обновления весов, считанные минуты.

**+ / −.** Сильно: трivial-простая, совместима со всем. Слабо: уступает SparseGPT за пределами 50% sparsity; нет апдейта весов → плохо комбинируется с extreme bitwidth quantization.

**Ссылки.** arXiv:2306.11695, https://github.com/locuslab/wanda

### A.3 SparseLLM (Bai et al., NeurIPS 2024)

**Суть.** Глобальное послойное pruning через расщепление целевой функции (ADMM-like). Прунит сразу под общую loss reconstruction, а не покомпонентно.

**Цифры.** На LLaMA-2 7B 70% unstructured: лучше SparseGPT на ~10–15% PPL.

**+ / −.** Глобальный взгляд → лучше при высоких sparsity ratios. Дороже: требует больше памяти на дуальные переменные.

### A.4 SliceGPT (Ashkboos et al., ICLR 2024)

**Суть.** Структурный pruning через invariance под ортогональным преобразованием RMSNorm-сетей. Применяется rotation Q к скрытым активациям, после чего «лишние» строки/столбцы удаляются с малыми потерями. Получается сокращение **размерности** скрытого состояния (например, 4096 → 3072), что даёт реальное ускорение и снижение памяти **без специальных kernel-ов**.

**Формула.** `W' = Q^T W Q`, далее `W_sliced = W'[:r, :r]`. Q подбирается так, чтобы скрытые состояния были компактны.

**Цифры.** LLaMA-2 70B при 25% slice сохраняет 96% zero-shot, 99% на 66B OPT. Inference cost 66% от dense на 40GB A100 (3 GPU вместо 4).

**+ / −.** Реальное ускорение без kernel-фокусов; ограниченная глубина (>30% slice — сильная просадка). Не комбинируется тривиально с per-row quantization.

**Ссылки.** arXiv:2401.15024

### A.5 LLM-Pruner / FLAP

**LLM-Pruner (Ma, Fang, Wang, NeurIPS 2023).** Coupled structural pruning по dependency-графу + LoRA-recovery. На LLaMA-7B 20% удаления + 3 ч LoRA восстанавливают ~94% качества.

**FLAP (Fluctuation-based Adaptive Pruning, AAAI 2024).** Fluctuation-метрика канала + retraining-free стандартизация важности + bias-compensation. Без retraining превосходит LLM-Pruner и structured Wanda на ~30% pruning.

**Ссылки.** arXiv:2305.11627, arXiv:2312.11983

### A.6 Plug-and-play / Dynamic Sparse Training

Семейство методов (RigL, GMP, DSnoT и т. п.), где маска обновляется во время дообучения. Для LLM прижились слабо из-за стоимости. Используется чаще как post-hoc «оживление» статической sparse-модели — DSnoT (Zhang et al., 2024) даёт +1–2% accuracy после Wanda без полного retraining.

---

## B. Low-rank / decomposition

### B.1 SVD-LLM (Wang et al., ICLR 2025)

**Суть.** Truncation-aware whitening: SVD применяется не к W, а к `W · L`, где L — Cholesky-фактор ковариации входов. Доказано, что прямая связь между обнулёнными сингулярными числами и реконструкционной ошибкой существует только после whitening. Дополняется sequential low-rank approximation для частичной компенсации.

**Формула.** `XX^T = LL^T`, `U Σ V^T = W L`, `W ≈ U_{:r} Σ_{:r} V_{:r}^T L^{-1}`.

**Цифры.** На LLaMA-7B при 20% compression — на 30–40% меньшая PPL-просадка чем у ASVD / FWSVD. При высоких compression (>40%) разрыв ещё больше.

**+ / −.** Сильно: математически чистая постановка, без retraining. Слабо: ниже 60% сжатия резко деградирует — реально low-rank даёт максимум 2–3× compression, что хуже квантования.

**Ссылки.** arXiv:2403.07378

### B.2 FWSVD, ASVD

**FWSVD (Hsu et al., 2022).** Fisher-weighted SVD: разложение применяется не к W, а к `diag(F)^{1/2} · W`. Учитывает важность параметров через Fisher information.

**ASVD (Yuan et al., 2023).** Activation-aware SVD: `W · diag(s)` с `s_i = ||x_i||`. Спойлер для SVD-LLM.

### B.3 LASER (Sharma, Ash, Misra, ICLR 2024)

**Суть.** Контринтуитивный результат: на выбранных слоях (обычно поздних FFN) **удаление** высокочастотных сингулярных компонент весов **улучшает** reasoning-perplexity и downstream-accuracy. Гипотеза — high-rank компоненты кодируют «шум» из шумных обучающих примеров.

**Формула.** `W ≈ U_{:r} Σ_{:r} V_{:r}^T` для тщательно выбранных (layer, matrix-type, r).

**Цифры.** На GPT-J 6B + CounterFact: 13.1% → 24.6% accuracy после LASER одного FFN слоя. На LLaMA-7B аналогичные приросты на TruthfulQA / TriviaQA.

**+ / −.** Бесплатный buff качества; работает плохо/непредсказуемо без перебора (layer, rank). Не самостоятельное сжатие, а коррекция.

**Ссылки.** arXiv:2312.13558, https://github.com/pratyushasharma/laser

### B.4 LoRA / QLoRA / DoRA / VeRA

**LoRA (Hu et al., ICLR 2022).** `W → W + BA`, `B ∈ R^{d×r}`, `A ∈ R^{r×k}`, r ≪ d. Тренируется только BA.

**QLoRA (Dettmers et al., NeurIPS 2023).** LoRA поверх 4-bit NF4-квантованной базы + double quantization + paged optimizers. Guanaco-65B на одной 48 GB GPU за 24 ч достиг 99.3% ChatGPT-уровня (Vicuna bench).

**DoRA (Liu et al., ICML 2024 oral).** Декомпозиция `W = m · (V / ||V||)` (magnitude + direction). LoRA применяется только к direction; magnitude — отдельный обучаемый скаляр на колонку. Стабильнее LoRA при низких r, без overhead на inference (после merge).

**VeRA (Kopiczko et al., ICLR 2024).** Frozen случайные A, B, обучаются только диагональные scaling-векторы → 10× меньше параметров чем LoRA при сравнимом качестве.

**Ссылки.** arXiv:2106.09685, arXiv:2305.14314, arXiv:2402.09353, arXiv:2310.11454

### B.5 Tensor-Train / Tucker в LLM

Tensorisation `W ∈ R^{d×k}` через TT-формат или Tucker-декомпозицию. Применялось к небольшим transformers (Tensorized Transformer, Ma 2019), на современных LLM мало работ — основная проблема: 4-bit квантование уже даёт 4× при меньших потерях. Tensor-Train становится интересен только для очень специфических матриц (embedding layers, MoE-router).

---

## C. Distillation

### C.1 MiniLLM (Gu et al., ICLR 2024)

**Суть.** Замена forward-KL на reverse-KL `D_KL(q_student || p_teacher)`. Reverse-KL — mode-seeking → student не «размазывается» по низковероятным регионам teacher-а, что критично для генеративных моделей. Single-step regularization + teacher-mixed sampling против reward hacking.

**Цифры.** GPT-2 760M ученик после MiniLLM vs SFT: Rouge-L +5–8 на Dolly/SelfInst. Llama-13B → 7B: +3–5% на reasoning-бенчмарках.

**Ссылки.** arXiv:2306.08543

### C.2 DistiLLM (Ko et al., ICML 2024)

**Суть.** Skewed KL (между forward и reverse) + adaptive on-/off-policy mix. Дешевле MiniLLM (на ~3× меньше teacher forward passes).

**Ссылки.** arXiv:2402.03898

### C.3 On-policy distillation / GKD (Agarwal et al., ICLR 2024)

**Суть.** Student генерирует последовательности, teacher даёт feedback (или logit). Снимает train-inference distribution shift. Лучше всех известных KD для авторегрессии. Используется в Gemma 2.

**Ссылки.** arXiv:2306.13649

### C.4 Sequence-level KD (Kim & Rush, 2016 → возрождение 2023)

Простейший: teacher генерирует, student fitted к `argmax`-последовательностям (или к softmax). Для LLM: на 30–70% удешевляет post-training. На квантованных моделях даёт +2–5% recovery.

### C.5 Self-distillation в процессе квантования

QuantSR, SDQ (self-distill-quant). Идея: на каждом шаге train student-quant с teacher = full-precision (или from prev step). Используется внутри EfficientQAT, GPTQ-with-distill, PV-Tuning (отчасти).

---

## D. QAT / BitNet line

### D.1 BitNet (Wang et al., 2023)

**Суть.** BitLinear: `y = absmax_quant(W_{±1}) · LayerNorm(x)`. Бинарные веса, FP16 активации, замена nn.Linear. Тренируется from-scratch с STE.

**Цифры.** BitNet-3B перплексия на уровне FP16-3B при том же compute. Линейная зависимость FLOPs от bit-width.

### D.2 BitNet b1.58 (Ma et al., 2024)

**Суть.** Тернарные {−1, 0, +1} веса (1.58 бит), absmean-quant. С 3B параметров достигает паритета с FP16-LLaMA по PPL и task-accuracy при кратном выигрыше по energy/latency.

**Цифры.** BitNet b1.58 2B 4T: open-weights, native ternary, ~comparable с LLaMA-3.2 1B / Qwen 2.5 1.5B на стандартных бенчмарках. bitnet.cpp гоняет 100B на CPU 5–7 tok/s.

**Ссылки.** arXiv:2310.11453, arXiv:2402.17764, https://github.com/microsoft/BitNet

### D.3 OneBit (Xu et al., NeurIPS 2024)

**Суть.** Post-training quantization в 1 бит: `W ≈ a · sign(W) · b^T`, где a, b — векторы per-row/per-col scaling. Инициализация через SVD от знаковой матрицы. Дотюнинг через KD.

**Цифры.** LLaMA-7B 1-bit OneBit: 81% от FP16 на zero-shot. Лучший known PTQ-1-bit (без native training).

**Ссылки.** arXiv:2402.11295

### D.4 BiLLM (Huang et al., ICML 2024)

**Суть.** PTQ ~1.08 bit. Разделение весов на salient (квантуются в 2 бита через двух-шаговое residual) и обычные (1 бит, bell-shaped partition). Берёт идею из SqueezeLLM-sparse + BitNet-binary, но без обучения.

**Цифры.** LLaMA-2 7B BiLLM: PPL Wiki2 ~32.5 (vs OneBit ~9.7 после KD-finetune; vs AQLM 2-bit + PV ~5.84). 1-bit без обучения — пока далеко от 2-bit AQLM.

**Ссылки.** arXiv:2402.04291

### D.5 LLM-QAT (Liu et al., 2023)

QAT через data-free distillation: teacher = FP16-pretrained, student = quantized; данные — генерации teacher-а. Решает проблему отсутствия pretrain data. W4A8 KV4 LLaMA-7B сравним с FP16.

### D.6 EfficientQAT (Chen et al., 2024)

**Суть.** Двухфазный QAT: (1) Block-AP — поблочное QAT всех параметров; (2) E2E-QP — fine-tune только step-size-ов end-to-end. Цена: 2-bit LLaMA-2 70B на одной A100-80G за 41 ч с просадкой <3 pp.

**Цифры.** 2-bit LLaMA-2 70B EfficientQAT: avg-acc 69.48 vs FP 72.41. На уровне AQLM-PV.

**Ссылки.** arXiv:2407.11062

---

## E. Outlier-aware / mixed methods

### E.1 SmoothQuant (Xiao et al., ICML 2023)

**Суть.** Эквивалентное преобразование `Y = (X / s) · (diag(s) · W)` мигрирует «трудность» с активаций на веса. После migration оба легко квантуются в INT8.

**Формула.** `s_j = max(|X_j|)^α / max(|W_j|)^{1-α}`, α≈0.5.

**Цифры.** W8A8 OPT-175B без просадки.

**Ссылки.** arXiv:2211.10438

### E.2 SpQR (Dettmers et al., ICLR 2024)

**Суть.** Sparse-quantized representation. Outlier-веса (≈1%) хранятся в sparse FP16; остальные — grouped 3-bit с двойной квантизацией групповых scale-ов.

**Цифры.** LLaMA-7B SpQR 3.94 bpp: <1% PPL-просадки. 33B на одной 24 GB GPU быстрее FP16-baseline на 15%.

**+ / −.** Сильно: near-lossless 4× сжатие. Слабо: sparse storage медленее на GPU, чем гомогенный AQLM/QuIP#.

**Ссылки.** arXiv:2306.03078

### E.3 SqueezeLLM (Kim et al., ICML 2024)

**Суть.** Dense-and-Sparse: (1) non-uniform quantization через k-means с весом sensitivities из диагонали Гессе; (2) outlier extraction в sparse-FP16. Бинарная аналогия — bitwidths не равномерные, а адаптивные.

**Цифры.** LLaMA-7B 3-bit: 2.1× меньше PPL-gap vs SOTA. 2.3× speedup vs FP16.

**Ссылки.** arXiv:2306.07629

### E.4 AWQ (Lin et al., MLSys 2024 Best Paper)

**Суть.** Активацио-aware per-channel scaling: `s_i = max(|X_i|)^α`, после чего вес `W/s` уходит в INT4, а активация `X·s` идёт в обычное dotproduct. По сути SmoothQuant для weight-only. Не требует back-prop, обобщается на новые домены.

**Цифры.** LLaMA-2-7B 4-bit AWQ: PPL 5.60 vs FP 5.47. Стандарт de-facto в vLLM / TensorRT-LLM / TGI.

**Ссылки.** arXiv:2306.00978, https://github.com/mit-han-lab/llm-awq

### E.5 OWQ (Lee et al., AAAI 2024)

Outlier-aware weight quantization: важные колонки оставлены в FP16, остальные — 3-бит. Лёгкий вариант SpQR.

### E.6 OmniQuant (Shao et al., ICLR 2024 spotlight)

**Суть.** Сочетание Learnable Weight Clipping (LWC) и Learnable Equivalent Transformation (LET): LWC обучает оптимальные пороги клиппинга весов, LET — обучаемое обобщение SmoothQuant. Block-wise reconstruction, без backprop через всю модель.

**Цифры.** W4A4 LLaMA-7B OmniQuant: первая работа с разумным W4A4. W2A16 LLaMA-7B: PPL 9.62 (vs AQLM ~6.6).

**Ссылки.** arXiv:2308.13137

---

## F. Свежие методы (2024-2026)

### F.1 QuIP (Chee et al., NeurIPS 2023)

**Суть.** Incoherence processing: умножение весов и Гессе на случайные ортогональные матрицы делает их «incoherent» — равномерно распределёнными по направлениям. После этого 2-bit нelement-wise quantization работает в разы лучше. Adaptive rounding по LDL-разложению Гессе.

**Цифры.** Первая работа с осмысленным 2-bit для LLM. LLaMA-2 70B 2-bit QuIP: PPL ~5.0 (плохо для 7B, ОК для 70B).

**Ссылки.** arXiv:2307.13304

### F.2 QuIP# (Tseng et al., ICML 2024)

**Суть.** QuIP + (a) Randomized Hadamard Transform вместо Kronecker-факторизации (быстрее, лучше теоретические incoherence-границы) + (b) Lattice codebooks (E8P на основе E_8 — оптимальная упаковка 8-мерного единичного шара) + (c) inter-layer fine-tuning.

**Цифры.** LLaMA-2 7B 2-bit QuIP#: PPL Wiki2 ~6.0 (vs AQLM 6.64). 50% peak memory bandwidth на A100.

**+ / −.** Сильно: фиксированный hardware-friendly codebook → быстрый kernel. Слабо: codebook не data-adaptive (в отличие от AQLM).

**Ссылки.** arXiv:2402.04396, https://github.com/Cornell-RelaxML/quip-sharp

### F.3 QTIP (Tseng et al., NeurIPS 2024)

**Суть.** Trellis-coded quantization: вместо VQ на больших векторах — статфул кодирование длинной последовательности через trellis (граф состояний). Кодирование = поиск пути минимальной дисторсии через Viterbi, O(2^L · T). Hardware-friendly bitshift trellis + compute-based Gaussian codes (не нужен большой codebook в памяти).

**Цифры.** LLaMA-3 70B 2-bit QTIP: PPL близко к 4-bit. Превосходит QuIP# при том же bitwidth.

**+ / −.** Сильно: линейная сложность по dimension вместо экспоненциальной у VQ. Слабо: Viterbi-encoding не тривиально параллелится на trainning-side.

**Ссылки.** arXiv:2406.11235

### F.4 HIGGS (Malinovskii et al., NAACL 2025)

**Суть.** Dataset-free квантование: (1) Hadamard rotation → веса ≈i.i.d. Gaussian; (2) MSE-optimal grid для гауссовых источников; (3) теорема линейности связи между layer-wise reconstruction error и model perplexity (`ΔPPL ∝ Σ_l ||W_l X_l - W_l^q X_l||^2 / норма`).

**Цифры.** Llama-3.1 8B 4-bit HIGGS: лучше GPTQ/AWQ без калибровки. Dynamic HIGGS (с калибровкой) — SOTA в 3–4 bit среди data-free.

**+ / −.** Сильно: не нужен калибровочный сет → robust. Слабо: ниже 3 бит вектор-квантование (AQLM/QuIP#) пока лучше.

**Ссылки.** arXiv:2411.17525

### F.5 VPTQ (Liu et al., EMNLP 2024)

**Суть.** Vector PTQ: GPTQ-style столбцовое сжатие, но codebook — векторный. Использует second-order optimization для совместной задачи (Hessian-aware codebook learning + assignment). Поддерживает residual-codebooks и outlier-расширение.

**Цифры.** LLaMA-2 70B 2-bit VPTQ: PPL Wiki2 ~3.93 (vs AQLM ~4.0, QuIP# ~4.16). LLaMA-3 70B 2-bit: на 4–7 PPL лучше прежнего SOTA. 1.6–1.8× inference speedup vs SOTA при 10–18% длительности квантования AQLM.

**+ / −.** Лучше или на уровне AQLM при кратно более быстром квантовании; родственная техника, отчасти конкурент.

**Ссылки.** arXiv:2409.17066, https://github.com/microsoft/VPTQ

### F.6 LeanQuant (Zhang & Kag, ICLR 2025)

**Суть.** Loss-error-aware grid: учит **нелинейную сетку уровней** (не min-max affine) так, чтобы дополнительно защитить веса, соответствующие outliers диагонали `H^{-1}`. Совместима с GPTQ-pipeline-ом, generalizes to non-uniform / affine.

**Цифры.** Llama-3.1 405B 4-bit LeanQuant — без существенной просадки; 2-bit лучше GPTQ/AWQ на десятки PPL.

**Ссылки.** arXiv:2407.10032

### F.7 PV-Tuning (Malinovskii et al., NeurIPS 2024 oral)

Расширение AQLM (см. `03_pv_tuning.md`). По сути не отдельный метод сжатия, а fine-tune-фреймворк для extreme-low-bit моделей: чередует P-step (оптимизация дискретных назначений) и V-step (оптимизация codebooks). Дает Pareto-optimal 2-bit для Llama-2.

**Ссылки.** arXiv:2405.14852

### F.8 GPTAQ (Li et al., ICLR 2026)

**Суть.** Asymmetric calibration в GPTQ: целевая функция — `||W_q X - W_FP X||^2` (full-precision target), а не `||W_q X - W X||^2` (рекурсивно квантованный target). Закрывает накопление ошибки между слоями.

**Цифры.** На LLaMA-3.1 405B 2-bit обходит GPTQ на 1–3 PPL.

**Ссылки.** arXiv:2504.02692 (GPTAQ)

### F.9 FineQuant, CRVQ, Pyramid VQ

**FineQuant.** Fine-grained per-column bit allocation.

**CRVQ (Channel-Relaxed VQ).** Расслабляет VQ на per-channel scaling — 38.9% улучшение PPL по сравнению с лучшим sub-2-bit PTQ.

**Pyramid VQ (Mahabadi et al., ICLR 2025).** Codebook на сфере через целочисленную решётку — не хранит codebook в памяти.

---

## G. Краткая сводка по битности и качеству

Llama-2 7B Wiki2 PPL (нижняя — лучше; FP16 ≈ 5.47):

| Метод            | bpp  | PPL   | Источник              |
|------------------|------|-------|-----------------------|
| FP16             | 16   | 5.47  | —                     |
| AWQ              | 4    | 5.60  | AWQ paper             |
| SpQR             | ~4   | 5.55  | SpQR paper            |
| GPTQ             | 3    | 6.61  | GPTQ original         |
| QuIP#            | 2    | ~6.0  | QuIP# paper           |
| VPTQ             | 2    | ~5.96 | VPTQ paper            |
| AQLM             | 2    | 6.64  | AQLM paper            |
| AQLM + PV        | 2    | 5.84  | PV-Tuning paper       |
| EfficientQAT     | 2    | 6.06  | EQAT paper            |
| BiLLM            | 1.08 | ~32.5 | BiLLM paper           |
| OneBit (KD)      | 1    | ~9.7  | OneBit paper          |

На 70B разрыв между методами 2-bit падает: все сходятся к FP16 ± 0.2–0.5 PPL.

---

## H. Источники (общий список)

- AQLM: arXiv:2401.06118, GitHub Vahe1994/AQLM
- PV-Tuning: arXiv:2405.14852
- GPTQ: arXiv:2210.17323
- SparseGPT: arXiv:2301.00774
- Wanda: arXiv:2306.11695
- SliceGPT: arXiv:2401.15024
- LLM-Pruner: arXiv:2305.11627; FLAP: arXiv:2312.11983
- SVD-LLM: arXiv:2403.07378; LASER: arXiv:2312.13558
- LoRA: arXiv:2106.09685; QLoRA: arXiv:2305.14314; DoRA: arXiv:2402.09353; VeRA: arXiv:2310.11454
- MiniLLM: arXiv:2306.08543; DistiLLM: arXiv:2402.03898; GKD: arXiv:2306.13649
- BitNet: arXiv:2310.11453; b1.58: arXiv:2402.17764; OneBit: arXiv:2402.11295; BiLLM: arXiv:2402.04291
- LLM-QAT: arXiv:2305.17888; EfficientQAT: arXiv:2407.11062
- SmoothQuant: arXiv:2211.10438; SpQR: arXiv:2306.03078; SqueezeLLM: arXiv:2306.07629; AWQ: arXiv:2306.00978; OmniQuant: arXiv:2308.13137; OWQ: arXiv:2306.02272
- QuIP: arXiv:2307.13304; QuIP#: arXiv:2402.04396; QTIP: arXiv:2406.11235
- HIGGS: arXiv:2411.17525; VPTQ: arXiv:2409.17066; LeanQuant: arXiv:2407.10032; GPTAQ: arXiv:2504.02692
- MatQuant: arXiv:2502.06786; CRVQ: TACL 2025
- Speculative-decoding hybrids: arXiv:2503.13565 (ML-SpecQD), arXiv:2410.11305 (QSpec)
