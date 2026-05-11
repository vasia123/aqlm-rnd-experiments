# 02. Результаты и бенчмарки

Данные собраны из arXiv:2401.06118 (Tables 1–4), arXiv:2405.14852 (PV-tuning), HuggingFace model cards `ISTA-DASLab/*`.

## 1. Llama-2 — WikiText-2 perplexity

### Режим ~2 бита/параметр

| Модель | Bits | AQLM | QuIP# | GPTQ | OmniQuant | FP16 |
|---|---|---|---|---|---|---|
| Llama-2 7B  | 2.02 | **6.59–6.64** | 8.22 | NaN | 11.06 | 5.12 |
| Llama-2 13B | 2.02 | **5.65** | 6.06 | 5.40e3 | 8.26 | 4.57 |
| Llama-2 70B | 2.07 | **3.94** | 4.16 | 7.22 | 6.55 | 3.12 |

### Режим ~3 бита/параметр

| Модель | AQLM | GPTQ | SpQR |
|---|---|---|---|
| Llama-2 7B  | **5.46** | 8.06 | 5.87 |
| Llama-2 13B | **4.82** | 5.85 | — |
| Llama-2 70B | **3.36** | 4.40 | — |

### С PV-Tuning поверх (arXiv 2405.14852)

PV-Tuning сдвигает Pareto-фронт ещё ниже. Цифры из таблиц статьи:

| Модель | Bits | AQLM (без PV) | + PV-Tuning |
|---|---|---|---|
| Llama-2 7B  | 2.02 | 6.64 | **5.84** |
| Llama-2 13B | 2.02 | 5.65 | **5.12** |
| Llama-2 70B | 2.07 | 3.94 | **3.78** |
| Llama-3 8B  | 1.01 | — | 12.13 |

В режиме ~1.5 бит PV-Tuning впервые делает Llama-2 пригодной к использованию.

## 2. Mixtral 8x7B (MoE)

| Bits | AQLM Wiki2 PPL | QuIP# | FP16 |
|---|---|---|---|
| 2.02 | **4.61** | 4.75 | 3.84 |

На «трудных» задачах вроде Arc Challenge AQLM выигрывает у QuIP# до +3 пунктов.

## 3. Zero-shot accuracy (avg по WinoGrande, PiQA, HellaSwag, ARC-e, ARC-c)

| Llama-2 70B | Bits | Avg Acc |
|---|---|---|
| FP16 | 16 | 72.4 |
| AQLM | 2.07 | **70.0** |
| QuIP# | 2 | 68.7 |
| AQLM+PV | 2.07 | **71.0+** |

Деградация Llama-2 70B → 2 бита AQLM составляет всего ~2 точки avg accuracy при 8× сжатии.

## 4. Inference speed

Из Table 4 статьи AQLM (RTX 3090 / Intel i9-13900K, batch 1, token generation):

| Setup | GPU speedup vs FP16 | CPU speedup vs FP32 |
|---|---|---|
| 1×16 (best accuracy) | **1.20–1.31×** | — |
| 2×8 | **до 1.6× GPU**, до 4.07× CPU | — |
| K×8 Numba | — | до **4×** |
| Triton (universal) | ~0.7× (slower) | — |

Llama-2 70B в 2 бита **умещается в 16 GB VRAM** и генерирует ~13 токенов/с на 3090 (мемори-баунд).

## 5. Размер моделей (HF checkpoints)

| Checkpoint | Размер на диске |
|---|---|
| Llama-2-7B-AQLM-2Bit-1x16 | ~1.6 GB |
| Llama-2-7B-AQLM-1Bit-1x8 | 1.34 GB (PPL 7.85) |
| Llama-2-70B-AQLM-2Bit-1x16 | ~16 GB (vs 130 GB FP16) |
| Llama-3-70B-AQLM-2Bit-1x16 | 21.9 GB |
| Mixtral-8x7B-AQLM-2Bit-1x16 | 12.6 GB (vs 87 GB FP16) |

## 6. Стоимость квантования

| Модель | Hardware | Время |
|---|---|---|
| Llama-2 7B  | 1× A100 80G | **~1 день** |
| Llama-2 13B | 1× A100 80G | ~2–3 дня |
| Llama-2 70B | 1× A100 80G | **10–14 дней** |
| Llama-2 70B | 8× A100 80G | ~3 дня 18 часов |
| Mixtral 8x7B | 4× A100 | несколько дней |

PV-Tuning поверх — дополнительно 1–3 дня на 8× A100.

## 7. Деградация vs битность (Llama-2 7B, Wiki2 PPL)

```
FP16     :  5.12
4-bit GPTQ: 5.83
3-bit AQLM: 5.46
2-bit AQLM: 6.64
2-bit AQLM+PV: 5.84
1.5-bit AQLM+PV: ~7.5
1-bit AQLM+PV: ~12+ (LLM становится плохо использовать)
```

## 8. Сравнительная таблица 2024–2025 SOTA в <3 bit

| Метод | Llama-2 7B 2-bit PPL | Llama-2 70B 2-bit PPL | Открытый код | Inference kernel |
|---|---|---|---|---|
| GPTQ 2-bit | >100 | 7.22 | ✓ | ✓ |
| QuIP# | 8.22 | 4.16 | ✓ | ✓ |
| AQLM | 6.64 | 3.94 | ✓ | ✓ (1.3–3× speedup) |
| **AQLM + PV-Tuning** | **5.84** | **3.78** | ✓ | ✓ |
| QTIP (NeurIPS'24) | ~5.8 | ~3.75 | ✓ | ✓ (FLUTE) |
| VPTQ (EMNLP'24) | сравнимо с AQLM | сравнимо | ✓ | ✓ (10× faster quant) |
| HIGGS (NAACL'25) | хуже AQLM, но data-free | — | ✓ | ✓ |
