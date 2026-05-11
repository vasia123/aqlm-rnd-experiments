# 15. Phase 2 — AQ# Hadamard rotation, результаты

## TL;DR

Phase 2 закрыта **отрицательным результатом**: AQ# (Hadamard pre-rotation) **не аппроксимируется** через post-hoc rotation + V-tune в разумные compute budget на 8 GB.

## Эксперименты

| Variant | Описание | PPL Wiki2 | Δ vs no-rotation baseline |
|---|---|---|---|
| baseline | AQLM-Phi3-2bit без rotation | **7.824** | 0 |
| **A** | Wrap + no tune | **8,440,876** | +catastrophic ⚠️ |
| **B-50** | Wrap + V-tune 50 steps (rev-KL T=2, lr=5e-6) | **240,871** | +catastrophic |
| **B-500** | Wrap + V-tune 500 steps | **40,712** | +catastrophic |

## Анализ

### Variant A — null hypothesis подтверждён

При оборачивании AQLM в `HadamardWrapper` без переучивания PPL взрывается до 8.4M. Это ожидаемо: codebooks были обучены под non-rotated weight distribution; rotation = катастрофическое распределение.

### Variant B — V-tune не догоняет

| Steps | PPL | Δ от prev | Steps×6 |
|---|---|---|---|
| 50 | 240k | — | — |
| 500 | 40k | −200k | +10× steps дают только 6× улучшение |

Loss динамика (500 шагов): блуждает в диапазоне 10–18, не сходится. Это **сублинейное** улучшение per step — экстраполируя, для достижения PPL=10 потребовалось бы **>10^4 шагов**, что на 4060 = >10 часов.

### Почему V-tune настолько неэффективен здесь

В Phase 1 KD-V-tune на не-rotated модели дал loss 0.2 за 50 шагов и улучшил PPL на 0.022 — модель была близка к minimum, малые updates.

В Phase 2 после rotation модель ОТКЛОНЕНА на огромное расстояние от minimum. Codebooks нужно **полностью переучить** (не подкорректировать). Но codes остаются прежними — они указывают на codebook entries которые СЕЙЧАС не соответствуют ничему полезному в rotated геометрии. Это та же проблема V-only без P-step что в Phase 1, но усиленная катастрофически.

## Что бы дало значение

**Полный AQ# (Variant C):**
1. Применить Hadamard к FP weights ДО квантования
2. Запустить полный AQLM квантование на rotated W (P+V из scratch)
3. Это требует FP-teacher + калибровочные активации + AQLM-engine в одной памяти. Phi-3-mini FP=7.6 GB → не влезает на 8 GB.

**Прогноз** (по QuIP# paper): улучшение PPL на 0.3–0.6 при правильной реализации, что превзойдёт PV-Tuning (−0.71). На A100 80GB реально, ~6–12 часов.

## R&D находки Phase 2

1. **Post-hoc rotation breaks AQLM полностью.** Это сильнее чем интуиция подсказывает — codebooks специфичны для non-rotated W distribution.

2. **V-tune не может compensate full structural change.** Sublinear convergence rate означает что для серьёзных модификаций (rotation, sparsity injection, etc.) нужен **либо переквантование, либо P-step**.

3. **Подтверждение архитектурного ограничения 8 GB hardware.** Многие R&D пути требуют переквантования с FP-teacher в памяти — недоступно на consumer-GPU.

## Технические артефакты

- `src/aqlm_rnd/rotation/rht.py` — pure-PyTorch randomized Hadamard (10/10 tests)
- `src/aqlm_rnd/rotation/wrapper.py` — HadamardWrapper для любого Linear-style модуля
- `scripts/eval_with_hadamard.py` — Variant A eval
- `scripts/run_aqsharp_v_tune.py` — Variant B train
- `scripts/eval_aqsharp_tuned.py` — Variant B eval

## Pivot к Phase 3 (ResAQ — low-rank residual)

Phase 3 — ResAQ — формально не требует переквантования, потому что мы добавляем **новые** trainable параметры (low-rank `UV^T`), не модифицируя существующие codebooks. Это:
- Не разрушает существующие codebooks (как Phase 2)
- Не требует P-step
- Дополнительная capacity → может реально улучшить PPL

Это правильный следующий шаг для R&D на 8 GB.

### Идея ResAQ для нашего сетапа

```python
class ResAQLinear(nn.Module):
    def __init__(self, qlin, rank=32):
        self.base = qlin                        # frozen AQLM (codes + codebooks)
        self.U = nn.Parameter(torch.randn(out, rank) * 0.01)  # NEW
        self.V = nn.Parameter(torch.randn(rank, in) * 0.01)   # NEW
    def forward(self, x):
        return self.base(x) + (x @ self.V.T) @ self.U.T
```

Bit-budget overhead для Phi-3-mini hidden=3072, rank=32: extra (3072+3072)*32 = 197K params × 2 bytes = 0.4 MB на слой = 51 MB на 128 модулей. Pretty minimal.

V-tune этих UV ratan теплее (no rotation) — V-tune sweet spot уже найден в Phase 1.

**Прогноз**: −0.05 to −0.15 PPL улучшение.
