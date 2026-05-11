# 09. Карта гибридов AQLM × смежные методы

Главный документ исследования. Цель — систематически перебрать **гибриды AQLM с другими методами сжатия** и приоритизировать по принципу `ожидаемый эффект × новизна / технические препятствия`.

Колонки:
- **Гибрид** — что соединяем.
- **Идея** — техническая суть в 2–4 предложениях.
- **Ожидаемый выигрыш** — что улучшит (качество, скорость, стоимость квантования, расширение домена).
- **Препятствия** — главные технические сложности.
- **Связанные работы** — где уже сделано / частично сделано / параллельная идея.
- **Статус** — `done` (полностью реализовано), `partial` (частично), `whitespace` (никто не делал).
- **Приоритет** — S/A/B/C, см. ниже.
- **Новизна** — high / med / low.

**Шкала приоритетов:**
- **S** — высокая ожидаемая ценность × whitespace или серьёзный gap → надо делать первым.
- **A** — высокая ценность, но конкуренты подошли близко, нужна дифференциация.
- **B** — интересная идея, но потенциал ограничен или high risk.
- **C** — академический интерес, низкая практическая отдача.

---

## I. Главная матрица

| # | Гибрид | Идея | Выигрыш | Препятствия | Связанные работы | Статус | Приоритет | Новизна |
|---|--------|------|---------|-------------|------------------|--------|-----------|---------|
| 1 | **AQLM + outlier-FP16 (SpQR-like)** | Извлекаем top-0.5–1% весов по `\|w\| · ||x||` (Wanda-метрика) или по Hessian-sensitivity, храним их в sparse FP16, остальные квантуем AQLM. Извне модель = `W_q + S_outlier`. | Снимает «хвост» MSE-распределения. Ожидаемо −0.3…−0.6 PPL на 2-bit Llama-2 7B. | Sparse-CSR матмул на GPU медленнее dense; нужен custom kernel (есть в SpQR). | SpQR, SqueezeLLM dense-sparse, OWQ. Авторы AQLM явно противопоставляют свой метод этому подходу. | partial (есть в SpQR, нет в AQLM) | **S** | med |
| 2 | **AQLM + Hadamard pre-rotation (QuIP-style)** | До AQ применяем RHT `W ← H W H^T`. Веса становятся ближе к i.i.d. Gaussian → codebook AQ работает в более «удобной» геометрии; уменьшается влияние outliers. | −0.2…−0.5 PPL на 2-bit; меньше зависимость от калибровки; возможна `dataset-free`-вариация (HIGGS-like). | RHT на 4096×4096 — несколько мс на forward; нужно вкомпилировать в kernel. Также придётся ротировать активации обратно. | QuIP, QuIP#, HIGGS, SpinQuant. | partial (QuIP# делает это с e8p-codebooks, не с AQ) | **S** | high |
| 3 | **AQLM + Trellis-Coded Quantization (QTIP-style)** | Заменяем beam search по дискретным назначениям на Viterbi-декодирование trellis-кода. Codebook остаётся обученным data-adaptive, но **последовательное** кодирование делает поиск exact, не приближённым. | Лучшая дисторсия при том же bpp; устраняет greedy-локальные минимумы AQ-beam search. | Viterbi не параллелится по dim; нужно совместить с input-aware loss (нелокальная). Trellis-state space большой. | QTIP (но там фиксированный codebook). | whitespace | **S** | high |
| 4 | **AQLM + LoRA recovery (over-frozen-quantized base)** | Поверх 2-bit AQLM-весов добавить `ΔW = BA`, обучаемые на target-домене. Аналог QLoRA, но с AQ-base вместо NF4. | Дешёвый adaptive fine-tune; уменьшение домен-shift просадки. | LoRA over AQ требует custom dequant в forward; AQ уже даёт `W ≈ Σ codes` → BA рискует «перекрыть» AQ-сигнал. | QLoRA, AQLM-PEFT integration (HF peft уже умеет). | done (HF PEFT) | **A** | low |
| 5 | **AQLM + PV-Tuning + KD-loss (вместо MSE)** | В block-wise fine-tune шаге PV-Tuning заменить MSE-loss `||W_q X - W X||^2` на KL `KL(p_teacher || p_student)` от **сквозного forward-а** на калибровке. Используем сигнал теacher-а через все слои. | Лучшая generalization: квантуем не «локально-минимизируем», а сохраняем функциональность. Ожидаемо +1–2% на zero-shot. | Дороже (full forward, full teacher); требует подбора температуры/балансировки. | LLM-QAT, EfficientQAT, BitNet a4.8. | partial | **S** | high |
| 6 | **AQLM + on-policy distillation** | После квантования и PV-Tuning делаем on-policy GKD-step: student-quantized генерирует, teacher = FP16 даёт логиты, RL-стиль loss. | Лучшее восстановление instruction-following / reasoning, особенно на 2-bit instruct-моделях, где SFT-теряется. | Дорогой rollout; нужна качественная teacher-инстанс; risk of mode collapse. | MiniLLM, GKD, Distillation in BitNet b1.58 2B 4T. | whitespace для AQLM | **A** | high |
| 7 | **AQLM + N:M structured sparsity внутри codebook** | Codebook-векторы сами ограничены 2:4 / 4:8 паттерном по measured dimension → можно использовать SparseTensorCores. Эквивалентно: `c_{m,k}` имеет принудительные нули в фиксированных позициях. | До 2× ускорения матмула на Ampere/Hopper. | AQ MSE сильно деградирует при ограничении codebook-структуры; нужно перестроить learning loop. | SparseGPT N:M, JaQ-papers. | whitespace | **B** | high |
| 8 | **AQLM поверх low-rank base (W ≈ AQ + UV^T)** | Двухуровневое представление: U V^T держит «системные» low-rank компоненты (большие сингулярные числа), AQ кодирует residual. Residual имеет меньшую дисперсию → AQ-codebook эффективнее. | На extreme bpp (1–1.5) может дать −0.5…−1 PPL. Меньший diameter codebook. | Нужно learn U, V совместно с AQ — non-convex; risk удвоения параметров если r неосторожно велик. | ResQ (low-rank residual + mixed-precision), LRQ. | whitespace для AQLM | **S** | high |
| 9 | **AQLM + LASER (selective rank truncation)** | До или после AQ применяем LASER к выборочным FFN-слоям. Идея: LASER **повышает** качество на reasoning → компенсирует часть quant-просадки. | +1–3% accuracy на reasoning (TruthfulQA, BBH) бесплатно. Не увеличивает bpp. | Подбор `(layer, matrix, r)` — дорогой grid-search. Не работает на всех слоях. | LASER, laserRMT. | whitespace для квантованных моделей | **A** | high |
| 10 | **AQLM + SliceGPT pre-rotation/slicing** | Сначала SliceGPT сокращает скрытый размер `d → d_s`, затем AQLM квантует получившиеся (меньшие) матрицы. | Совокупное сжатие, реальное ускорение от уменьшения d (без специальных kernel). | SliceGPT уже теряет 1–4% accuracy; накопление потерь с AQ может быть жёстким. | SliceGPT + GPTQ (есть в paper). | partial | **B** | med |
| 11 | **AQLM + LLM-Pruner (structured)** | Сначала coupled structural pruning (20–30%), затем AQLM квантование оставшегося. LoRA-recovery шаг между. | Доп. 20–30% памяти + speedup от меньшего d. | Pruning накапливает ошибку с AQ; LoRA recovery требует тренировки. | LLM-Pruner + GPTQ известно. | partial (с GPTQ), whitespace с AQLM | **B** | med |
| 12 | **AQLM + SmoothQuant pre-processing** | До AQ применяем SmoothQuant `s_j = max\|X_j\|^α / max\|W_j\|^{1-α}`, мигрируем outliers с активаций на веса. Но AQLM — weight-only, активации FP16; поэтому смысл — выравнять per-channel дисперсию W перед AQ. | Меньше outliers в W → лучшая работа codebook-а; повышение numerical stability. | Это уже делается через `groups`/scales в AQLM; чисто новизны мало. | SmoothQuant, AWQ. | partial | **C** | low |
| 13 | **AQLM + AWQ scaling** | Per-channel scaling `W' = W · diag(s)`, оптимизируем `s` по активо-чувствительности. После — AQ на W'. | Снижение PPL за счёт лучшей шкалы; AQLM уже частично делает per-group scaling. | Совместная оптимизация s + codebook рискует превратиться в OmniQuant-like. | AWQ, OmniQuant. | partial | **B** | low |
| 14 | **AQLM + LeanQuant loss-aware grid** | Учить не равномерную сетку codebook, а loss-error-aware grid: codebook-точки распределены плотнее там, где `H^{-1}_{ii}` велик. | Защита outlier-Hessian-весов без sparse storage. | AQ codebook learned, поэтому отчасти уже делает это; добавить явную loss-aware регуляризацию. | LeanQuant. | whitespace | **A** | med |
| 15 | **AQLM + BitNet-style native QAT** | Тренируем модель **с нуля** с AQ-codebooks в forward (STE через nearest-code). Codebooks обновляются end-to-end. | Self-distill эффект; потенциально лучшее качество на bpp = 1.5–2. | Дорого (full pretraining). Требует disclosure градиента через assignment-step. | BitNet, BitNet b1.58. | whitespace | **B** | high |
| 16 | **AQLM + Matryoshka codebooks (nested bpp)** | Один codebook хранит вложенные подкодбуки: `C_1 ⊂ C_2 ⊂ C_4` → можно выбирать bpp на inference. `M=1, 2, 4` — частный случай. | Один артефакт квантования обслуживает разные сценарии (mobile vs server). | Совместная оптимизация на multi-bpp loss не тривиальна. | MatQuant, MatGPTQ. | whitespace для VQ | **A** | high |
| 17 | **AQLM + Mixture of Codebooks (per-token routing)** | Routing function (как MoE-gate) выбирает один из K codebooks для каждой строки/группы весов. Похоже на product quantization, но с обучаемым gate. | Может улучшить fit weight-clusters. Эффективен для MoE-LLM. | Усложнение kernel-а; gate должен быть детерминированным или хранимым. | MoE-quant (Mixture-Compressor, EAC-MoE). | whitespace для AQLM | **B** | high |
| 18 | **AQLM + dynamic codebook update at inference** | На лету (online) обновлять codebook по активациям текущего batch — фактически test-time adaptation. | Адаптация к домену. | Слишком дорого для inference; нет ясного смысла в production. | Test-time training papers. | whitespace | **C** | med |
| 19 | **AQLM + Speculative decoding (AQLM как draft)** | Использовать сильно квантованную AQLM (1–2 bpp) как draft-модель для full-precision target. Token acceptance остаётся высокий благодаря AQLM-качеству. | 2–3× speedup без потери качества target. | Требует совместимости архитектур (одинаковая токенизация); kernel-stack для AQLM-draft. | ML-SpecQD (MXFP4 draft), QSpec. | whitespace для AQLM | **S** | high |
| 20 | **AQLM + DoRA fine-tuning** | DoRA-magnitude/direction split применять не к full-rank W, а к dequant-W. После training — направление обновляется LoRA-стилем, магнитуда — скаляр на колонку. | Стабильнее QLoRA при low-rank, особенно на 2-bit base. | DoRA требует распаковки нормы → dequant полностью; overhead. | DoRA, NF4+LoRA. | whitespace для AQLM | **B** | med |
| 21 | **AQLM + Tensor-decomposition внутри codebook** | Codebook не как набор векторов, а как TT/CP-разложение. Уменьшает память на сам codebook (для больших M). | Меньше overhead от codebook → можно увеличить M. | Дешифровка TT-codebook на GPU сложнее. | Tensorized embeddings. | whitespace | **C** | high |
| 22 | **AQLM + Early-exit / Layer-dropout** | После AQ-квантования некоторые слои становятся «лёгкими» по точности → можно динамически их пропускать на простых токенах. | Inference-time speedup на 10–30%. | Калибровка thresholds; risk consistency-проблем. | LayerSkip, Draft&Verify. | whitespace в комбинации | **B** | med |
| 23 | **AQLM + KV-cache VQ (CommVQ-style, единый codebook стиль)** | Распространить AQ-codebook-подход на KV-cache (а не только веса). Совместная codebook-architecture для W и KV. | Снижение KV memory в 4–8×; критично для long-context. | KV меняется на каждом токене → нужен online encoding; latency. | CommVQ, KIVI, GEAR. | whitespace для AQLM-стиля | **A** | high |
| 24 | **AQLM + Wanda outlier mask + KD-recover** | Wanda определяет topk salient weights, эти веса остаются в FP16; AQLM квантует остальное; KD-recover дотягивает. Лёгкий вариант гибрида 1. | Дешевле SpQR-схемы (Wanda без backprop, без Hessian-inverse). | Wanda-метрика менее точна чем SpQR-Hessian. | Wanda + SpQR-style. | whitespace | **B** | med |
| 25 | **AQLM + Sparse 2:4 + Hadamard pre-rot** | Тройной гибрид: 2:4 sparsity → RHT-rotation → AQ. Все три выигрыша сразу. | Theoretically: 2× speedup × 8× compression × incoherence-quality. | Очень сложный pipeline; накопление ошибок. | ничего «всё-в-одном» нет. | whitespace | **A** | high |
| 26 | **AQLM + GPTAQ asymmetric calibration** | Для block fine-tune использовать FP-полупрецизионный target вместо рекурсивно-квантованного → меньше накопление ошибки между блоками. | −0.3…−0.7 PPL на длинных моделях (70B+). | Требует хранения FP-активаций → удвоение памяти при калибровке. | GPTAQ. | whitespace для AQLM (но идея применима тривиально) | **A** | med |
| 27 | **AQLM + per-expert codebooks для MoE** | В Mixtral/DeepSeek-MoE/Llama-4: отдельный AQ-codebook на каждого эксперта, либо shared codebook + per-expert scaling. | Лучшее качество MoE-квантования; меньше cross-interference. | Память на codebooks ×N_experts; routing-aware fine-tune. | Mixture-Compressor, EAC-MoE. | whitespace | **S** | high |
| 28 | **AQLM + Auto-regressive code prediction (KD на сами коды)** | Учить teacher-decoder, предсказывающий коды AQLM → можно использовать для (а) ускорения квантования (вместо beam search), (б) generation-aware compression. | Стоимость квантования ×0.1 (no beam search); потенциально лучшая generalization. | Teacher обучать дорого; новая абстракция. | NPQ-like, decoder-quantization. | whitespace | **B** | high |
| 29 | **AQLM + Hadamard + non-uniform codebook (HIGGS hybrid)** | Pre-rotation Hadamard → веса i.i.d. Gaussian → MSE-optimal grid + AQLM-беспоисковая инициализация. По сути HIGGS, но codebook AQ-обучаемый. | Близко к (2) + (3). Достижение dataset-free режима. | Совмещение data-free (HIGGS) и data-adaptive (AQ) — оксюморон, нужна редизайн loss-а. | HIGGS. | whitespace | **A** | high |
| 30 | **AQLM + OmniQuant LWC/LET совместная оптимизация** | Учим LWC (clipping thresholds) и LET (equivalent transformation matrices) **одновременно** с AQ-codebooks. Всё в одной block-wise задаче. | Лучшее использование codebook-диапазона; устранение outliers «до» AQ. | Сильно усложняет оптимизацию; локальные минимумы. | OmniQuant. | whitespace для AQLM (OmniQuant — scalar quant) | **A** | high |

---

## II. По темам (свёрнутый взгляд)

### Pruning × AQLM
- **№1 (SpQR-outliers)** — S. Самый очевидный gap. AQLM явно избегает sparse storage; гибрид нарушает «гомогенный» дизайн, но эмпирически должен дать −0.3…−0.6 PPL на 2-bit.
- **№7 (N:M внутри codebook)**, **№25 (2:4 + RHT + AQ)** — B/A. Hardware-выигрыш есть; качественный риск.
- **№10 (SliceGPT)**, **№11 (LLM-Pruner)** — B. Скорее ortogonalно: SliceGPT уменьшает d, AQLM — bpp; legit composition.

### Low-rank × AQLM
- **№8 (AQ + UV^T)** — S. Whitespace, high potential.
- **№9 (LASER)** — A. Дёшево, asymmetric upside.
- **№14 (LeanQuant grid)** — A. Малая ценовая надбавка.

### Distillation × AQLM
- **№5 (KD-loss в PV)** — S. Самый дешёвый upgrade существующего pipeline.
- **№6 (on-policy)** — A. Дороже, но необходимо для instruct-моделей.
- **№28 (predict codes)** — B. Дальняя стратегическая ставка.

### QAT × AQLM
- **№15 (BitNet-style native AQ)** — B. Слишком дорого для академических лабораторий, но крайне интересно для индустрии.
- **№26 (GPTAQ asymmetric)** — A. Дешёвый low-hanging fruit.

### Outlier-handling × AQLM
- **№1 (SpQR-out)**, **№24 (Wanda mask)** — S/B.
- **№13 (AWQ scaling)**, **№12 (SmoothQuant pre)** — B/C. Mostly redundant.

### Новые VQ-методы × AQLM
- **№2 (Hadamard pre-rot)**, **№3 (TCQ replace beam)** — S/S. Главные whitespace-направления.
- **№29 (HIGGS-hybrid)** — A.
- **№16 (Matryoshka)** — A.
- **№17 (MoE-codebooks)** — B.
- **№27 (per-expert MoE)** — S.

### Inference acceleration
- **№19 (speculative draft)** — S. Прямой product-impact.
- **№22 (early-exit)** — B.
- **№23 (KV-cache VQ)** — A. Расширяет AQLM за пределы только-весов.

### Adaptation
- **№4 (LoRA)** — A. Существует.
- **№20 (DoRA)** — B.
- **№18 (dynamic codebook)** — C.

---

## III. Топ-приоритеты (резюме)

**S-tier (whitespace + большой эффект):**
1. №3 — AQLM + Trellis-coded codes (замена beam search на Viterbi)
2. №2 — AQLM + Hadamard pre-rotation (incoherence)
3. №8 — AQLM + low-rank residual base
4. №1 — AQLM + outlier-FP16 (контр-программа авторов)
5. №27 — AQLM + per-expert MoE-codebooks
6. №19 — AQLM как draft в speculative decoding
7. №5 — AQLM + KD-loss в block fine-tune

**A-tier (требует дифференциации):**
9, 14, 16, 23, 25, 26, 29, 30, 6.

**B-tier (interesting но рискованно):**
7, 10, 11, 13, 15, 17, 20, 22, 24, 28, 21.

**C-tier (low-impact):**
12, 18.

Детальный разбор top-5 S-tier — в `10_top_bets.md`.
