# 04. Практическая реализация и использование

## 1. Установка

```bash
pip install aqlm[gpu,cpu]   # Python ≥ 3.10
# опционально:
pip install transformers>=4.38 peft accelerate
```

Пакет `aqlm` содержит CUDA-, Triton- и Numba-ядра для разных конфигураций.

## 2. Использование готовых моделей

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained(
    "ISTA-DASLab/Llama-2-7b-AQLM-2Bit-1x16-hf",
    torch_dtype="auto",
    device_map="auto",
    trust_remote_code=True,
)
tok = AutoTokenizer.from_pretrained("ISTA-DASLab/Llama-2-7b-AQLM-2Bit-1x16-hf")
print(tok.decode(model.generate(**tok("Hello", return_tensors="pt").to("cuda"),
                                max_new_tokens=64)[0]))
```

Все готовые чекпоинты публикуются под организацией **ISTA-DASLab** на HuggingFace Hub.

## 3. Доступные конфигурации ядер

| Codebooks × Bits | Notation | Где быстро | Когда выбирать |
|---|---|---|---|
| 1 × 16 | `1x16` | CUDA GPU (1.3×) | максимальное качество |
| 2 × 8 | `2x8` | CUDA GPU (3.0×) | баланс speed/accuracy |
| K × 8 | `Kx8` | CPU Numba (4×) | edge / CPU inference |
| K × N | универсальный | Triton (~0.7×) | research / новые conf |

## 4. Квантование собственной модели

Из репозитория (упрощённо):

```bash
torchrun --nproc-per-node=$NUM_GPUS main.py \
    --model_path=meta-llama/Llama-2-7b-hf \
    --dataset=pajama \
    --nsamples=1024 \
    --val_size=128 \
    --num_codebooks=1 --nbits_per_codebook=16 --in_group_size=8 \
    --beam_size=5 \
    --relative_mse_tolerance=0.01 \
    --finetune_lr=1e-4 --finetune_max_epochs=10 \
    --save=$OUT_DIR \
    --offload_activations
```

Затем (опционально) PV-Tuning:

```bash
torchrun --nproc-per-node=$NUM_GPUS finetune.py \
    --base_model meta-llama/Llama-2-7b-hf \
    --quantized_model $OUT_DIR \
    --update_codes \
    --update_codebooks_and_scales \
    --update_non_quantized_parameters \
    --lr 3e-4 --code_lr 1e-2 --beam_size 5
```

## 5. Требования к железу для квантования

| Модель | Min GPU | Рекомендуется | Время |
|---|---|---|---|
| 7B  | 1× A100 80G (или 2× 40G с offload) | A100 80G | ~1 день |
| 13B | 1× A100 80G | A100 80G | 2–3 дня |
| 70B | 8× A100 80G | 8× A100 80G | ~4 дня (с PV доп ~3) |
| Mixtral 8x7B | 4–8× A100 | A100 80G | несколько дней |

`--offload_activations` нужен для всех моделей ≥13B на одной 80G карте. RAM системы ≥256 GB рекомендуется.

## 6. Калибровочный датасет

- По умолчанию **RedPajama** (subset) или **C4**. Для instruct-моделей — желательно instruct-mix.
- `nsamples` обычно 1024–4096 последовательностей × 4096 токенов = ~16–67 млн токенов.
- **Чувствительность к датасету подтверждена**: на out-of-domain калибровке PPL может прыгать на 0.3–1.0 пункта.
- Для мультиязычных моделей — нужен мультиязычный калиб; иначе деградация на не-английском особенно заметна (см. issue в репо).

## 7. Совместимость с LoRA / PEFT

C `aqlm >= 1.0.2` и `peft >= 0.10`:

```python
from peft import LoraConfig, get_peft_model
lora = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj","v_proj"])
model = get_peft_model(model, lora)
# adapter обучается в fp16; базовые веса остаются 2-bit AQLM
```

Adapter веса остаются полноточными (fp16), но это всего ~0.1–1% параметров, поэтому общий размер растёт незначительно.

## 8. Инференс-серверы

- **vLLM**: частичная поддержка, см. issue #3439 (статус — есть PR-ы, не во всех релизах).
- **TGI** (HuggingFace text-generation-inference): see issue #1699, поддержка через `aqlm` backend.
- **llama.cpp**: НЕТ нативной поддержки AQLM (используют GGUF Q2_K и аналоги, которые проще).

## 9. Типичные ошибки и подводные камни

1. **OOM на квантовании 70B на одном GPU без offload** → всегда передавайте `--offload_activations`.
2. **CUDA-ядро не подгружается** при `1x16` на старых GPU (Pascal/Volta) — нужен Ampere+ (sm_80+).
3. **Очень медленный quant при больших `beam_size`** — beam search доминирует; на 7B время масштабируется ~линейно по `k`.
4. **Несовместимость version'ов `aqlm` и `transformers`**: при обновлении одного часто ломается inference. Лочьте версии (`aqlm==1.1.x`, `transformers==4.45.x`).
5. **CPU-инференс** через Numba — настройте OMP threads: `OMP_NUM_THREADS=8` ощутимо влияет.

## 10. Размеры и скорость в продакшен-сценарии

Реальные замеры в community (Reddit r/LocalLLaMA, kaitchup blog):

- **Llama-2-70B 2-bit AQLM** на RTX 3090 (24 GB): помещается, ~12–13 tok/s.
- **Mixtral-8x7B 2-bit** на T4 16GB (Colab free): помещается с ~5 tok/s.
- **Llama-3-70B 2-bit** на A6000 48GB: ~25 tok/s.

См. также демо-ноутбук: https://colab.research.google.com/drive/1-xZmBRXT5Fm3Ghn4Mwa2KRypORXb855X
