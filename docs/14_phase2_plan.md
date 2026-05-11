# 14. Phase 2 — AQ# Hadamard pre-rotation, план реализации

## Контекст

Phase 1 (KD-V-tune) дала верифицированное микро-улучшение −0.022 PPL Wiki2 на Phi-3-mini-AQLM-2bit. Главный bottleneck — отсутствие P-step (требует FP-teacher в памяти, что не влезает на 8 GB).

Phase 2 (AQ# Hadamard rotation) теоретически ортогонально PV-Tuning и не требует FP-teacher в runtime, что делает её **правильным следующим шагом** для R&D на 8 GB.

## Идея AQ# (из docs/10_top_bets.md Bet #2)

В QuIP/QuIP# показано: рандомизированное Hadamard-преобразование `H = (1/√d) D · H_d` делает weight-distribution incoherent — близким к sub-Gaussian, без выбросов на отдельных координатах. Это улучшает любую vector-quantization-схему.

```
W̃ = H_L · W · H_R           (H_L, H_R — RHT)
W̃ ≈ AQ(W̃) = Σ_m C_m[B_m]    (стандартный AQLM на rotated weights)
y = (H_L^T · AQ(W̃)) · (H_R · x)
```

При инференсе rotation применяется через fast Hadamard transform за O(d log d).

## Ключевая проблема для 8 GB hardware

**AQ# в paper требует переквантовать модель** (поскольку codebooks обучаются под rotated W). На 8 GB полное квантование Phi-3-mini AQLM — те же multi-hour issues что были с TinyLlama.

## Три варианта реализации с разной строгостью

### Вариант A — Post-hoc rotation simulation (быстрый, не aligned с paper)

Применить Hadamard к **runtime activations** перед/после existing quantized layers. Это математически НЕ эквивалентно paper-AQ# (там codebooks обучены под rotated W). Цель: измерить **изолированный эффект rotation** на готовую модель.

```python
class HadamardWrapper(nn.Module):
    def __init__(self, qlin, seed_L, seed_R):
        self.qlin = qlin
        self.H_L = generate_rht(qlin.out_features, seed_L)
        self.H_R = generate_rht(qlin.in_features, seed_R)

    def forward(self, x):
        x_rotated = fht(self.H_R, x)
        y_rotated = self.qlin(x_rotated)
        y = fht(self.H_L.T, y_rotated)
        return y
```

**Ожидаемый результат:** ухудшение PPL (codebooks не учитывают rotation), но даёт baseline для "no-rotation" comparison.

### Вариант B — Rotation + KD-V-tune (средняя сложность)

1. Обернуть quantized model в Hadamard pre/post-rotation
2. Применить наш KD-V-tune flow (codebooks tune под rotated W)
3. Сравнить с Phase 1 best (no rotation)

Это **наш собственный гибрид** — не paper AQ#, но в духе. Может дать улучшение vs Phase 1, если rotation "облегчает" задачу для V-tune.

### Вариант C — Полный AQ#: re-quantize with rotation (тяжёлый, требует A100)

1. Загрузить FP Phi-3-mini, применить Hadamard к weights
2. Запустить полный AQLM квантование на rotated weights
3. Сохранить + eval

Это требует ~10+ часов A100 для Phi-3-mini. Не реализуемо на 8 GB.

## Рекомендация для следующей сессии

**Начать с Варианта A** (1 день работы):
- Реализовать `HadamardWrapper`
- Применить к Phi-3-mini-AQLM-1x16
- Измерить PPL без any tuning
- Это даст null-hypothesis для последующих экспериментов

Если результат указывает на жизнеспособность — перейти к **Варианту B** (1-2 дня):
- Скомбинировать HadamardWrapper + KD-V-tune (наша Phase 1 инфраструктура)
- Eval

**Вариант C** — после получения доступа к A100/H100.

## Технические детали реализации Hadamard

### Генерация рандомизированного Hadamard transform

```python
def random_diagonal_sign(d: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.bernoulli(torch.full((d,), 0.5), generator=g) * 2 - 1
```

Hadamard matrix `H_d` существует для d = power of 2 (Sylvester construction). Для Phi-3-mini hidden=3072 — не power of 2 (3072 = 1024 × 3). Нужен Hadamard-блочная декомпозиция: 3 × H_1024.

### Fast Hadamard Transform

Для d = 2^k — стандартная Sylvester FHT в `O(d log d)`. Можно использовать GPU-implementation из `fast-hadamard-transform` pip-package.

Для d не power of 2 — block diagonal FHT.

### Bit-budget

AQ# добавляет 2 seeds per layer (для H_L, H_R) — 8 байт overhead на layer. Не существенно.

## Прогнозы

- **Вариант A**: PPL ухудшится на ~0.1-0.5 (rotation rotates W но codebooks for original).
- **Вариант B**: возможно улучшение на 0.05-0.15 vs Phase 1 best, если rotation помогает V-tune.
- **Вариант C** (если будет hardware): улучшение на 0.3-0.6 (по QuIP# результатам).

## Артефакты следующей сессии

- `src/aqlm_rnd/rotation/rht.py` — генерация RHT, fast Hadamard
- `src/aqlm_rnd/rotation/wrapper.py` — HadamardWrapper
- `scripts/eval_aqsharp.py` — eval с RHT
- `scripts/run_aqsharp_v_tune.py` — Вариант B train loop

## Pre-requisites

- Установить `fast-hadamard-transform` через uv (если есть pre-compiled wheel под Ampere/Ada)
- Если нет — реализовать через нативный PyTorch (O(d log d) recursive)
