# 12. Коррекция: PV-Tuning уже делает KL-distillation

## Что обнаружено

При чтении исходников `AQLM_upstream/finetune.py:937-972` и `AQLM_upstream/src/memory_efficient_loss.py` выяснилось: **upstream PV-Tuning уже использует forward-KL distillation от teacher-logits**, а не MSE на активациях.

Конкретные функции:
- `compute_loss_on_batch` — основной loss во внешнем цикле PV-Tuning.
- `compute_kl_divergence_loss_values` — memory-efficient KL через token-chunking + gradient checkpointing.
- Формула: `KL(p_student || p_teacher)` через `F.kl_div(input=student_logprobs, target=teacher_logprobs, log_target=True, reduction="batchmean")`.

Это **forward-KL на финальных logits** (после lm_head), token-wise, без feature-level или intermediate-layer компонентов.

## Где в `10_top_bets.md` была ошибка

Цитата из Bet #4 (исходная):

> «PV-Tuning сейчас минимизирует MSE между квантованной и FP-активациями поблочно. Это локальная цель — не оптимизирует фактическую model performance.»

**Неверно.** PV-Tuning делает global KL на logits — это не локальный и не MSE-loss. Block-MSE используется в фазе **stock-AQLM finetune** (`AQLM_upstream/src/finetune.py:finetune_groupwise`) — это другой этап, до PV-Tuning.

Корректная картина двухступенчатого пайплайна:

```
[1] stock-AQLM init:    block-wise MSE на активациях per-decoder-layer
                        → assigns codes + initial codebooks
[2] PV-Tuning (опц.):   global forward-KL на logits, end-to-end через всю модель
                        → P-step (assignments) + V-step (codebooks, scales)
```

## Что это меняет для Phase 1

Цель «заменить MSE на KL» **частично уже достигнута** в upstream. Но whitespace всё ещё есть — и существенный:

| Идея | Сделано в upstream? | Новизна |
|---|---|---|
| Forward-KL на final logits | ✅ да | — |
| Memory-efficient chunked KL | ✅ да | — |
| **Feature-level KD** (per-block hidden states) | ❌ только last hidden state | Высокая |
| **Reverse-KL** (`KL(student‖teacher)` → `KL(teacher‖student)`, MiniLLM-style) | ❌ нет | Высокая (mode-coverage tradeoff) |
| **Top-k truncated KL** (фокус на основных режимах) | ❌ нет | Средняя |
| **On-policy sequence-level KD** (student-generations как target) | ❌ нет | Высокая (instruction-tune качество) |
| **Mixed loss** (combined block-MSE + global-KL + feature-KD) | ❌ только KL | Средняя |
| **JS-divergence** или **Wasserstein** вместо KL | ❌ нет | Низкая–средняя (исследовательский интерес) |
| **Distillation temperature schedule** | ❌ T=1 fixed | Низкая |

## Обновлённая постановка Phase 1: KD-PV+

**Новая цель.** Расширить existing-KL-loss-pipeline PV-Tuning одним или несколькими дополнительными компонентами:

```
L_total = α · KL_final(p_S || p_T)              # уже есть в upstream
        + β · feature_KD                          # NEW: per-block hidden-state KD
        + γ · reverse_KL(p_T || p_S)              # NEW: mode-coverage regularizer
        + δ · on_policy_KL                        # NEW: student-generated → teacher
```

### Минимальный экспериментальный план (обновлённый)

1. **Baseline.** Stock PV-Tuning (forward-KL only) → PPL Wiki2, MMLU.
2. **Ablation A.** + feature_KD на 4 точках (после блоков N/4, N/2, 3N/4, last). Эти 4 точки — экономия памяти; полный per-block слишком тяжёл.
3. **Ablation B.** Заменить forward-KL на mixed `α·forward + (1-α)·reverse` для `α ∈ {1.0, 0.7, 0.5, 0.3, 0.0}`.
4. **Ablation C.** + on-policy KD: 256 sequences из student-generations, KL по ним.
5. Финальная конфигурация — best-by-ablation, прогон на Llama-2-7B на арендованной GPU.

### Acceptance criteria (обновлённые)

- Feature-KD: ≥0.1 PPL улучшение vs forward-KL only.
- Reverse-KL mix: лучшая MMLU/HellaSwag accuracy (по hypothesis — reverse-KL даёт более sharp distribution).
- Final composition: ≥0.15 PPL Wiki2 vs stock PV-Tuning на TinyLlama-1.1B 2-bit.

### Гипотеза, почему это работает

Forward-KL `KL(p_S || p_T)` имеет **mean-seeking** свойство: студент покрывает все режимы teacher, включая редкие. На extreme-quantization (2-bit) ёмкость студента ограничена — он не может «покрыть всё». Reverse-KL `KL(p_T || p_S)` — **mode-seeking**: студент концентрируется на dominant modes, что для ограниченной ёмкости часто лучше.

Feature-KD добавляет промежуточные supervision-signal-ы — особенно важно когда конечный KL слабо различим из-за «schoolbook» эффекта (одни и те же простые токены).

### Изменённые риски

- Feature-KD добавляет ~2× memory: нужно хранить teacher hidden states для 4 точек. Mitigation: pre-compute и cache на диск (мы уже сделали `build_teacher_cache.py`).
- Reverse-KL имеет zero-gradient при p_T(x)=0: нужна smoothing.
- On-policy KD требует sampling из student — может быть нестабильно в начале training.

## Что переименовать

- В `10_top_bets.md` Bet #4 нужно перечитать заголовок: «AQLM + KD-loss в PV-Tuning» → **«AQLM + расширенный multi-component KD»**.
- В `11_implementation_order.md` Phase 1 description обновляется этим документом.

## Урок R&D #1

Перед формулировкой новизны — читать source code, а не только paper. Это сэкономило бы день работы и было поймано в Phase 1, а не позже. **Правило на проект: каждая ставка перед стартом фазы валидируется через прямое чтение upstream-кода.**

---

## Addendum #2: upstream использует REVERSE-KL, не forward-KL

При написании unit-тестов для `aqlm_rnd/losses/kd.py` пойман баг: мой `forward_kl_loss` и `reverse_kl_loss` возвращали идентичные значения на любых распределениях. Причина — тонкость PyTorch API:

```python
F.kl_div(input=A, target=B, log_target=True)
  = Σ exp(B) · (B − A)
  = Σ p_target · (log p_target − log p_input)
  = KL(p_target || p_input)        # !!! аргументы переставлены семантически
```

Upstream `compute_loss_on_batch` (finetune.py:966–971):

```python
F.kl_div(input=student_logprobs, target=teacher_logprobs, log_target=True)
  = Σ p_teacher · (log p_teacher − log p_student)
  = KL(p_teacher || p_student)
  = REVERSE-KL (mode-seeking)
```

И `compute_kl_divergence_loss_values` (memory_efficient_loss.py:69) — то же самое.

**Это означает: upstream PV-Tuning уже использует mode-seeking distillation.** Гипотеза «reverse-KL лучше для extreme-quantization» (которую я записал в первом addendum выше) — уже реализована в upstream, это не whitespace.

### Что ОСТАЛОСЬ whitespace для Phase 1

| Идея | Сделано в upstream? | Whitespace |
|---|---|---|
| Mode-seeking (reverse-KL) на final logits | ✅ да | — |
| **Mean-seeking (forward-KL)** на final logits | ❌ нет | **Да** — обратная гипотеза |
| **Mixed forward+reverse** (skew-KL family) | ❌ нет | Да |
| **Feature-level KD** (per-block hidden states) | ❌ нет | Да |
| **Top-k truncated KL** | ❌ нет | Да |
| **On-policy sequence KD** (student-generations) | ❌ нет | Да |
| Distillation temperature scheduling | ❌ T=1 | Да (low novelty) |

### Обратная гипотеза для Phase 1

Если upstream использует reverse-KL (mode-seeking) и это уже хорошо работает для PV-Tuning AQLM 2-bit:

- **H1.** Forward-KL может давать лучший zero-shot avg, особенно на задачах, требующих покрытия всех режимов teacher (например, code generation, multilingual). Reverse-KL «коллапсирует» на dominant modes → теряет разнообразие.
- **H2.** Mixed (α·forward + (1-α)·reverse) с `α≈0.3-0.5` даст оптимальный trade-off: основная mass на dominant modes (как сейчас в upstream) + лёгкая регуляризация на coverage редких токенов.
- **H3.** Forward-KL хуже на PPL Wiki2 (т.к. mean-seeking «размазывает» distribution) — но лучше на reasoning (MMLU/ARC).

### План эксперимента (уточнённый)

Phase 1 sweep:
- α ∈ {0.0, 0.3, 0.5, 0.7, 1.0}  — где 0.0 = чистый reverse-KL (upstream baseline), 1.0 = чистый forward-KL
- Метрики: PPL Wiki2/C4, MMLU, HellaSwag, ARC-c.
- Гипотеза: оптимум при α ∈ (0, 1), не на краях.

### Урок R&D #2

PyTorch `F.kl_div` API — известная ловушка, упоминается в issues PyTorch. Перед формулировкой гипотезы «X лучше Y», где X и Y — KL-варианты, **всегда писать unit-тест** на synthetic с manual-formula reference. Это поймало бы баг за 5 минут.

### Артефакты

- `src/aqlm_rnd/losses/kd.py` — содержит и `forward_kl_loss` (правильный), и `upstream_kl_loss` (1-в-1 как upstream, фактически reverse), и `reverse_kl_loss` (явный mode-seeking). Все три используются в ablation Phase 1.
- `tests/test_kd.py:test_upstream_is_reverse_kl` — assert что upstream-формула эквивалентна reverse-KL.
- `tests/test_kd.py:test_forward_and_reverse_kl_differ` — assert что forward != reverse на несимметричных распределениях.
