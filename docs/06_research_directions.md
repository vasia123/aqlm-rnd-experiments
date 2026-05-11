# 06. Направления исследований и улучшений AQLM

Это самая важная для R&D глава: что в AQLM можно улучшить, и где находятся открытые задачи.

## A. Алгоритмические улучшения beam search / E-step

Beam search в MRF — главный bottleneck (>50% времени квантования). Идеи:

1. **ICM / coordinate descent** вместо beam — переход к итеративным локальным обновлениям; параллелизация по группам.
2. **LP-relaxation / SDP-relaxation** MAP-задачи: для маленьких `M`, `B` решаемо; даёт оценку оптимума.
3. **Learned proposal distributions**: маленькая neural net предсказывает кандидатов в коды по `X Xᵀ` структуре, beam search использует их как priors → меньше iterations.
4. **Gumbel-softmax / continuous relaxation** дискретных кодов на ранних эпохах + дискретизация в конце. Подобно VQ-VAE с straight-through.
5. **GPU-параллельный beam** по группам — текущая реализация плохо параллелит, особенно с offload.
6. **Adaptive beam width**: расширяем beam там, где MSE ещё высокий; на ранних слоях `k=20`, на хорошо сходящихся `k=2`.

## B. Альтернативные декомпозиции вместо чистой Additive

7. **Residual Vector Quantization (RVQ)** вместо AQ: `w ≈ Q_1(w) + Q_2(w − Q_1) + …`. Греди, без MRF. Уже сделано в **VPTQ (EMNLP 2024)** — 10× быстрее квантование при сравнимом качестве. Идея — гибрид RVQ-init + AQLM-refine.
8. **Product-Additive Quantization** (LSQ из IR): сначала PQ, затем AQ на остатке. Меньше комбинаторика.
9. **Trellis-coded quantization (TCQ)** в духе **QTIP (NeurIPS 2024)**: dim ≥100 при линейной стоимости. Гибрид AQ-кодбук + trellis-кодирование индексов.
10. **Hash codes / OPQ** для индексов — компрессия самих кодов `b` если повторяются.

## C. Hardware-aware codebook design

11. **Кодбуки с структурой Hadamard / Kronecker**, ускоряющей умножение через FFT-like схемы — снижает декомпресс на инференсе.
12. **2-битные кодбуки с симметрией ±1, ±s**: позволяет fused INT8 / FP8 GEMM на современных GPU (Hopper FP8).
13. **Lookup-table-based decompression** в shared memory — оптимизация под Tensor Cores.
14. **Joint codebook search with inference cost** в objective: minimize MSE + λ · decode_FLOPs.

## D. Mixed-precision per-layer / per-module

15. **Per-layer M, B**: layers более чувствительные к ошибке (attention output, first/last MLP) → больше бит; «безопасные» — меньше. Sensitivity через Fisher (как в SqueezeLLM) или Hessian trace.
16. **Per-channel bit allocation** — каналы с outliers в `X` получают больше бит.
17. **Bit-budget allocation как knapsack**: цель — min total perplexity при заданном суммарном размере (см. LLM-MQ, ScaleBITS).

## E. Outlier handling в духе SpQR

18. **Hybrid AQLM + sparse outliers**: 99% весов в AQLM 2-bit + 1% «outlier-каналов» в fp16 в CSR-формате. Простое расширение, может дать +0.5 PPL на Llama-3.
19. **Adaptive outlier threshold** при block FT: фиксировать топ-k нестабильных групп в fp16 динамически.
20. **Hadamard pre-rotation** (как в QuIP#) перед AQLM — гасит outliers, делает распределение весов более «изотропным» → меньше нужно битов для тех же accuracy. Этот гибрид экспериментально проверим.

## F. Калибровка

21. **Streaming / online calibration**: обновлять статистики `X Xᵀ` инкрементально, чтобы можно было «дотюнить» уже квантованную модель на новой домен-выборке без полного re-quant.
22. **Robust calibration** через worst-case mixed datasets — снижает чувствительность к выбору датасета.
23. **Self-distillation calibration**: учитель — FP16-модель сама на себя, ученик — quant. Текущий block-FT по сути это и делает, но локально; глобальная distill loss + PV-tune может выиграть.

## G. Application к не-весам

24. **Activations quantization** через AQLM-decomposition активаций (но не статически, а с быстрым online encoder). Аналог CommVQ для KV.
25. **KV-cache**: применить AQLM-кодбуки к key/value тензорам. CommVQ уже делает additive для KV с RoPE-commutativity — но кодбуки там простые; полные AQLM-кодбуки могут дать больший gain.
26. **Gradient quantization** при дообучении LoRA — экономия памяти оптимизатора.

## H. MoE

27. **Per-expert codebooks** в Mixtral/DeepSeek-MoE — каждый эксперт получает свой набор кодбуков (вместо общего). Эксперты различаются по специализации; общий codebook сейчас субоптимален.
28. **Mixed precision for hot/cold experts**: горячие эксперты (часто активируемые по статистике роутинга) — больше бит; редкие — меньше.
29. **Quantize the router carefully** — сейчас в fp16, но при правильном подходе можно 4-битить без потери roiting accuracy.
30. См. **MoPEQ** (arXiv 2509.02512, 2025) — Mixture of Mixed Precision Quantized Experts — направление быстро развивается.

## I. Дистилляция во время квантования

31. **End-to-end distillation loss** вместо MSE block-loss — учить квантованную модель сразу на logit-mathing с FP16 учителем. Уже частично сделано в PV-tuning через CE; обобщить до полной KD (KL-div + intermediate matching).
32. **Layer-skip distillation**: за пределами одного transformer-блока — пары блоков сразу.
33. **Task-aware distillation** — квантование «под задачу» (instruction following), а не под Wiki2 PPL.

## J. Связь с современными методами (2024–2026)

| Метод | Год | Сильная сторона | Идея для AQLM |
|---|---|---|---|
| **QuIP#** | 2024 | Hadamard incoherence + E8 lattice | использовать pre-rotation перед AQLM |
| **QTIP** | NeurIPS 2024 | TCQ, dim≥100 | заменить AQ-индексы на trellis-коды |
| **VPTQ** | EMNLP 2024 | RVQ, 10× быстрее quant | гибрид RVQ-init + AQLM finetune |
| **HIGGS** | NAACL 2025 | data-free, MSE-optimal grid | использовать как initialization |
| **CommVQ** | ICML 2025 | additive VQ для KV, RoPE-commutative | расширить AQLM на KV |
| **PV-Tuning v2** | future | beyond STE | добавить trust-region на V-step |
| **FineQuant** | 2024 | mixed precision granular | per-channel bit alloc для AQLM |
| **AWQ evolutions** | 2024–25 | activation-aware scaling | scale-rotation перед AQLM |
| **EfficientQAT** | 2024 | end-to-end QAT за один день | альтернативный fine-tune процесс |
| **LeanQuant** | ICLR 2025 | loss-error-aware grid | заменить MSE на loss-direct |

## K. Теоретические направления

34. **Сходимость PV-step** на полной LM задаче (currently — heuristic).
35. **Information-theoretic lower bounds** на bits/param для заданного качества.
36. **Связь с rate-distortion theory** для весов трансформера как «гауссовского источника после Hadamard-transform» (так делает QTIP).
37. **Когда AQ Pareto-доминирует RVQ и наоборот** — открыто.

## L. Инженерия и интеграция

38. **Поддержка ROCm / Intel GPU / Apple Silicon** — рынок зависим от железа.
39. **Прямая интеграция в llama.cpp** — резко расширит adoption.
40. **JIT-codebook compile** — превратить кодбук в LLVM/PTX функцию, специализированную под GEMM.

## TL;DR — топ-5 идей с быстрым потенциалом

1. **AQLM + RVQ-init** (ускорение quant в ~5–10×, потенциально без потери качества).
2. **AQLM + Hadamard pre-rotation** (QuIP#-стиль, потенциально +0.3 PPL).
3. **Per-layer/per-channel mixed M,B** (вероятно +0.2 PPL и/или -10% bits).
4. **AQLM-encoder для KV-cache** (open ниша, большая практическая ценность для long context).
5. **MoE-aware AQLM: per-expert codebooks** (Mixtral / DeepSeek-MoE / Llama-4).
