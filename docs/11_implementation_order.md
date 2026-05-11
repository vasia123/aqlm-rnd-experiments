# 11. Порядок реализации S-tier ставок

Документ задаёт **технологический стек** проекта и **последовательность фаз**. Логика — каждая следующая фаза переиспользует инфраструктуру предыдущей. Пятая ставка (MoE-AQ) откладывается до появления доступа к A100/H100; первые четыре прорабатываются на RTX 4060 Laptop 8 ГБ + при необходимости арендованной GPU на финальную валидацию 7B.

## Сводная таблица затрат

| Ранг | Ставка | Инж. часы | Compute | Глубина изменений | Риск | Зависит от |
|---|---|---|---|---|---|---|
| 1 | **KD-PV** (#4) | 1–2 нед | 3–5× PV-Tuning | Только новый loss поверх готового pipeline | Низкий | Phase 0 |
| 2 | **AQ#** Hadamard (#2) | 2–3 нед | ≈ AQLM stock | Pre/post-rotation + переработка calibration | Низкий | Phase 0 |
| 3 | **ResAQ** low-rank (#3) | 3–4 нед | ≈ AQLM + SVD-init | Joint solver + кастом kernel (две части) | Средний | Phase 0, желательно Phase 2 (rotation как реляризатор) |
| 4 | **TCQ-AQ** Viterbi (#1) | 6–8 нед | +30–50% к AQLM | Замена core assignment-search; trellis-метрика с Hessian | Средне-высокий | Phase 0, желательно Phase 2 |
| 5 | **MoE-AQ** (#5) | 4–6 нед | A100 80GB обязателен | Per-expert kernel + routing-aware codebook sharing | Высокий | Все предыдущие + аренда GPU |

## Принципы

1. **Сначала reproducibility, потом новизна.** До любых модификаций — воспроизвести baseline AQLM на маленькой модели и убедиться, что цифры сходятся.
2. **Маленькие модели для итерации, 7B для валидации.** Pythia-160M / TinyLlama-1.1B / Qwen-0.5B — для быстрых циклов. Llama-2-7B — только для финальной таблицы перед публикацией.
3. **Один эксперимент — один git-коммит.** История = log результатов.
4. **Метрики автоматизированы с первого дня.** PPL Wiki2/C4 + lm-evaluation-harness zero-shot — общий eval-pipeline, который переиспользуют все 4 ставки.
5. **8 ГБ — это режим прототипа.** Финальные таблицы по 7B/13B — на арендованной A100.

---

## Phase 0 — Setup (общая инфраструктура)

**Цель.** Подготовить окружение, переиспользуемое всеми ставками.

**Deliverables.**
- Виртуальное окружение `uv` с pinned зависимостями.
- Форк официального AQLM-репо (`Vahe1994/AQLM`) в `/home/vasis/projects_hobby/AQLM/AQLM/`.
- Скрипт `eval/run_eval.py` — PPL Wiki2/C4 + минимальный zero-shot (HellaSwag/PIQA/ARC-easy) через `lm-eval-harness`.
- Воспроизведённый baseline: AQLM-квантование TinyLlama-1.1B или Pythia-410M до 2-bit, цифры зафиксированы в `results/baseline.json`.
- Teacher-кэш: FP16 логиты + per-block hidden states на calibration-выборке (C4 1024 sequences, len=2048). Хранится в `cache/teacher/`.
- Smoke-test: `python -m aqlm.quantize --tiny` отрабатывает без OOM на 8 ГБ.

**Acceptance criteria.**
- Воспроизведённая PPL отличается от опубликованной не более чем на 5%.
- Eval-pipeline на одной квантованной модели полностью отрабатывает за <30 минут на 4060.

**Время.** 3–5 дней.

---

## Phase 1 — KD-PV (Bet #4)

**Цель.** Подменить MSE-loss в P/V-итерациях PV-Tuning на KD-loss (KL-логиты + feature-distillation).

**Deliverables.**
- Модуль `aqlm/losses/kd.py` — `kd_logits_loss(z_T, z_S, T)`, `kd_features_loss(h_T, h_S)`.
- Расширенный PV-Tuning loop в `pv_tune.py`:
  - α·MSE + β·KL_logits + γ·MSE_features
  - teacher-forward с offload на CPU (важно для 8 ГБ)
  - early-stopping per-block на регрессии MSE
- Hyperparam sweep `(α, β, γ)` на TinyLlama-1.1B: 8 точек, halving search.
- Финальная таблица: TinyLlama-1.1B 2-bit baseline AQLM / +PV-Tuning / +KD-PV, метрики PPL + 5 zero-shot.
- (Опционально, на арендованной GPU) Llama-2-7B 2-bit финальная цифра.

**Acceptance criteria.**
- На TinyLlama-1.1B: KD-PV даёт ≥0.15 PPL Wiki2 vs stock PV-Tuning при equal compute budget.
- Reasoning-бенчмарки (ARC-Challenge, HellaSwag) ≥ baseline.
- Никакого регресса на C4.

**Главные риски.** Mode-collapse в P-step при больших β; OOM при teacher-forward на 8 ГБ → решается activation checkpointing + bf16-teacher.

**Время.** 1.5 недели.

**Что переиспользуется дальше.** Teacher-cache, eval-pipeline, sweep-infra — для всех остальных фаз.

---

## Phase 2 — AQ# (Bet #2, Hadamard pre-rotation)

**Цель.** Добавить рандомизированный Hadamard-transform до AQ-квантования; intergированный fused FHT-kernel на inference.

**Deliverables.**
- Модуль `aqlm/rotation/rht.py`:
  - `apply_rht(W, seed)` — `W ← H_L · D_L · W · D_R · H_R`
  - `fused_fht_kernel` — заимствование из QuIP# (или triton-реализация)
- Patch в quantize loop: rotation **до** AQ + сохранение `(seed_L, seed_R)` рядом с codebook.
- Calibration pipeline: rotated activations (нужно прокинуть rotation через предыдущие слои).
- Ablation: RHT vs only-diagonal-D vs no-rotation на TinyLlama-1.1B.

**Acceptance criteria.**
- На TinyLlama-1.1B 2-bit: AQ# даёт ≥0.3 PPL Wiki2 vs stock AQLM **без** PV-Tuning.
- Inference latency overhead от FHT ≤10%.
- Композиция KD-PV + AQ# даёт суммарный выигрыш.

**Главные риски.** Calibration pipeline требует rotation-aware activations предыдущих слоёв — это самая трудоёмкая часть. Mitigation: начать с per-layer независимой ротации (без cross-layer propagation), сравнить.

**Время.** 2–3 недели.

**Что переиспользуется дальше.** Rotation-machinery — для ResAQ (low-rank после rotation работает по-другому) и TCQ-AQ (rotated weights → лучше подходят для trellis).

---

## Phase 3 — ResAQ (Bet #3, low-rank residual)

**Цель.** Представить `W = U V^T (FP16) + R`, где `R` квантуется AQLM.

**Deliverables.**
- Модуль `aqlm/decomp/lowrank.py`:
  - `svd_init(W, r)` — top-r SVD как warm-start
  - `alternating_solver(W, r, M, K, B)` — iterate `(U,V) ↔ AQ(R)`
- Custom kernel `linear_resaq`: `y = U(V^T x) + AQ(B)x` (две части складываются).
- Bit-budget калькулятор — для `(r, M, K, group_size)` оценить эффективный bpp.
- Ablation: `r ∈ {0, 8, 16, 32, 64}`, выбор слоёв (только FFN-down / только attention / all).
- Композиция с AQ# (rotated low-rank residual).

**Acceptance criteria.**
- На TinyLlama-1.1B 2.3 bpp: ResAQ ≤ AQLM 2.5 bpp (matches при меньшей памяти).
- Inference-overhead от UV-части ≤15% (low-rank GEMM дёшев).

**Главные риски.** Joint-optimization non-convex → нужно warm-start; могут быть слои, где low-rank часть бесполезна. Mitigation: per-layer adaptive `r`.

**Время.** 3–4 недели.

---

## Phase 4 — TCQ-AQ (Bet #1, Viterbi assignment)

**Цель.** Заменить beam search в AQLM на trellis-coded quantization с Viterbi decoding.

**Deliverables.**
- Модуль `aqlm/search/trellis.py`:
  - `viterbi_assign(W, codebooks, H)` — input-aware ML-decoding
  - Trellis topology: state-space из `2^L`, transitions
- Адаптация codebook-update: closed-form M-step при trellis-constraints на assignments.
- Сравнение beam search vs Viterbi: reconstruction error, compute time, downstream PPL.
- Композиция: AQ# + TCQ-AQ (rotation + exact decoding) — flagship-комбинация.

**Acceptance criteria.**
- На TinyLlama-1.1B 2-bit: TCQ-AQ даёт ≥0.2 PPL vs beam search в равных условиях.
- Квантование медленнее не более чем в 2× (Viterbi плохо параллелится по T, но параллелится по rows).

**Главные риски.** Trellis-state space может разорвать `M × K`-структуру AQ — возможно, придётся работать с M=1 и большим L; quadratic edge weights из Hessian увеличат state. Это самая исследовательская часть.

**Время.** 6–8 недель.

---

## Phase 5 — MoE-AQ (Bet #5) — ОТЛОЖЕНО

Требует Mixtral 8×7B и A100 80GB. Возврат после Phase 1–4 + получение доступа к серьёзной GPU.

---

## Общая последовательность

```
Phase 0  ──►  Phase 1 (KD-PV)  ──►  Phase 2 (AQ#)  ──►  Phase 3 (ResAQ)  ──►  Phase 4 (TCQ-AQ)
                  │                       │                      │                      │
                  └─── teacher-cache ─────┴─── rotation-mach ────┴────── eval-infra ────┘
                              (переиспользуется всеми последующими фазами)
```

**Общая оценка.** Если работать последовательно — 4 ставки занимают 13–17 недель чистого времени. Параллелизация возможна на Phase 2 + Phase 3 (разные люди), но в одиночку — последовательно.

**Финальный deliverable всех 4 фаз.** Сводная таблица на Llama-2-7B 2-bit:

| Метод | PPL Wiki2 | PPL C4 | Avg zero-shot |
|---|---|---|---|
| AQLM stock | 6.64 | — | — |
| + PV-Tuning | 5.84 | — | — |
| + KD-PV | ? | ? | ? |
| + AQ# | ? | ? | ? |
| + ResAQ | ? | ? | ? |
| + TCQ-AQ | ? | ? | ? |
| Best composition | ? | ? | ? |
