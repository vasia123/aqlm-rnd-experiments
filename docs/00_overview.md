# 00. Обзор AQLM

## Что это

**AQLM (Additive Quantization for Language Models)** — алгоритм post-training-квантования весов LLM до экстремально низких битностей (2–3 бита на параметр), основанный на классическом методе **Additive Quantization (AQ)** из области approximate nearest neighbor search (Babenko & Lempitsky, 2014).

Ключевая идея: вместо того чтобы квантовать каждый скалярный вес независимо (scalar quantization, как в RTN/GPTQ) или каждую группу весов независимым кодом (как в SqueezeLLM/QuIP#), AQLM представляет группу из `g` соседних весов как **сумму `M` векторов-кодвекторов**, каждый из которых выбран из своего обучаемого кодбука размера `2^B`.

Получается, что каждая группа кодируется `M·B` битами кодов + амортизированная стоимость хранения кодбуков (которая ~0 для крупных моделей).

## Авторы и аффилиации

- **Vage Egiazarian** — Yandex Research / HSE University / Skoltech
- **Andrei Panferov** — HSE University / Yandex Research
- **Denis Kuznedelev** — Yandex Research / Skoltech
- **Elias Frantar** — IST Austria (группа Dan Alistarh)
- **Artem Babenko** — Yandex Research (соавтор оригинальной AQ из 2014)
- **Dan Alistarh** — IST Austria / Neural Magic

Интересная деталь: Artem Babenko — один из изобретателей оригинального Additive Quantization (Babenko & Lempitsky, CVPR 2014), который тут переносится на LLM. Elias Frantar — автор GPTQ и SparseGPT. То есть в работе соединены экспертиза в VQ-методах и в LLM-квантовании.

## Публикации

| Версия | Площадка | Дата |
|---|---|---|
| arXiv v1 | https://arxiv.org/abs/2401.06118 | 11 января 2024 |
| arXiv v2/v3 | обновления | весна 2024 |
| **ICML 2024** | https://proceedings.mlr.press/v235/egiazarian24a.html | основная публикация |
| Расширение **PV-Tuning** | https://arxiv.org/abs/2405.14852 (NeurIPS 2024, **oral**) | 23 мая 2024 |

## Официальный репозиторий и артефакты

- GitHub: https://github.com/Vahe1994/AQLM
- HuggingFace организация с pre-quantized чекпоинтами: https://huggingface.co/ISTA-DASLab
- PyPI пакет инференс-ядер: `pip install aqlm[gpu,cpu]` (требует Python ≥ 3.10)
- Интегрирован в:
  - `transformers` (с v4.38)
  - `peft` (LoRA поверх AQLM с aqlm 1.0.2)
  - `vllm` (частично, см. issue vllm-project/vllm#3439)

## Ключевые цифры (для motivation)

| Модель | Bits/param | Размер | Wiki2 PPL (AQLM) | FP16 baseline |
|---|---|---|---|---|
| Llama-2 7B | 2.02 | ~1.6 GB | **6.64** | 5.12 |
| Llama-2 13B | 2.02 | ~3.1 GB | **5.65** | 4.57 |
| Llama-2 70B | 2.07 | ~16 GB | **3.94** | 3.12 |
| Mixtral 8x7B | 2.02 | ~12.6 GB | **4.61** | 3.84 |

Для сравнения, QuIP# при тех же 2 битах на Llama-2 7B даёт PPL 8.22 (то есть AQLM выигрывает ~1.6 пункта).

## Почему это считается прорывом

1. **Первый Pareto-оптимальный метод <3 бит/параметр.** До AQLM никто не мог опускаться ниже 3 бит без катастрофической потери качества.
2. **2-битная 70B-модель помещается в 16 GB.** Это меняет UX: Llama-2 70B запускается на одной consumer-карте (A6000, иногда даже 3090 с offload).
3. **Замкнутый инференс**: репозиторий поставляется с CUDA/Triton/Numba-ядрами, дающими **ускорение 1.2–3.0× относительно FP16** на GPU и до 4× на CPU.
4. **Гомогенный формат**: в отличие от SpQR (smart + sparse outliers) или SqueezeLLM (dense + sparse), AQLM — однородный формат без разреженности, что упрощает реализацию ядер.

## Краткая позиция в ландшафте

```
Scalar quant (RTN, GPTQ, AWQ) ─── 4 bit ─── 3 bit ─┐
                                                   ├─ AQLM/QuIP# Pareto frontier <3 bit
Sparse + dense (SpQR, SqueezeLLM) ── 3-4 bit ──────┘
                                                   │
Trellis (QTIP, 2024) ──────────────────────────── <2 bit с PV-tuning ──── будущее
```

См. подробности в `01_algorithm.md` и `02_results_benchmarks.md`.
