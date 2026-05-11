"""TrainableAQLinear: drop-in замена aqlm.QuantizedLinear с differentiable codebooks.

Формат aqlm-hf слоя (по `ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16`):
  codebooks: [num_codebooks=1, K=2^nbits, out_group_size=1, in_group_size]  bf16
  codes:     [out_features, n_groups, num_codebooks]  int16 (treated as uint16)
  scales:    [out_features, 1, 1, 1]  bf16   (per-row scale)
  bias:      [out_features] | None  bf16

Forward (наш ручной путь):
  W[i, j*g:(j+1)*g] = scale[i] * codebook[ codes[i, j, c] for each c, summed ]
  y = x @ W.T + bias

В этом проекте `num_codebooks=1` и `out_group_size=1` — это AQLM 1x{B} конфигурация.
Multi-codebook (num_codebooks>1) поддерживается через суммирование codebook entries.

Trainable: codebooks (continuous), scales. Codes — discrete, в buffer (V-tuning).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrainableAQLinear(nn.Module):
    """Differentiable wrapper around AQLM-quantized linear layer.

    Принимает оригинальный `aqlm.QuantizedLinear` или совместимый объект
    с атрибутами codebooks/codes/scales/bias/in_features/out_features/
    in_group_size/num_codebooks.
    """

    @classmethod
    def from_quantized(cls, qlin) -> "TrainableAQLinear":
        """Создать TrainableAQLinear, переиспользуя тензоры qlin без клонирования.

        ВНИМАНИЕ: после вызова qlin.codebooks/scales/bias станут shared с новым модулем.
        Используется когда qlin будет заменён в parent-модуле сразу же.
        """
        return cls(
            codebooks=qlin.codebooks.detach(),
            codes=qlin.codes.detach(),
            scales=qlin.scales.detach(),
            bias=qlin.bias.detach() if qlin.bias is not None else None,
            in_features=qlin.in_features,
            out_features=qlin.out_features,
            in_group_size=qlin.in_group_size,
            num_codebooks=qlin.num_codebooks,
        )

    def __init__(
        self,
        *,
        codebooks: torch.Tensor,
        codes: torch.Tensor,
        scales: torch.Tensor,
        bias: torch.Tensor | None,
        in_features: int,
        out_features: int,
        in_group_size: int,
        num_codebooks: int,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.in_group_size = in_group_size
        self.num_codebooks = num_codebooks
        self.codebook_size = codebooks.shape[1]
        self.n_groups = codes.shape[1]
        assert codebooks.shape == (num_codebooks, self.codebook_size, 1, in_group_size), \
            f"unexpected codebooks shape {codebooks.shape}"
        assert codes.shape == (out_features, self.n_groups, num_codebooks)
        assert self.n_groups * in_group_size == in_features

        # Trainable continuous parameters. Без clone — старый QuantizedLinear
        # после convert_aqlm_model_to_trainable будет заменён → ссылка отпадёт.
        self.codebooks = nn.Parameter(codebooks)
        self.scales = nn.Parameter(scales)
        # Discrete, frozen (V-tuning). codes в aqlm-hf хранятся как int16,
        # но трактуются как uint16. Храним в int32 (4× меньше long): достаточно
        # для codebook_size ≤ 2^31.
        codes_unsigned = (codes.long() & 0xFFFF).to(torch.int32)
        self.register_buffer("codes", codes_unsigned)

        if bias is not None:
            self.bias = nn.Parameter(bias)
        else:
            self.register_parameter("bias", None)

    def dequantize_weight(self) -> torch.Tensor:
        """Восстановить W [out_features, in_features] из (codebooks, codes, scales)."""
        if self.num_codebooks == 1:
            # Быстрый путь: одна codebook
            cb = self.codebooks.squeeze(0).squeeze(1)  # [K, in_group_size]
            # codes: [out_features, n_groups, 1] → squeeze
            codes_flat = self.codes.squeeze(-1)  # [out_features, n_groups]
            w = cb[codes_flat]  # [out_features, n_groups, in_group_size]
        else:
            # Multi-codebook: сумма entries из каждого codebook
            w = None
            for c in range(self.num_codebooks):
                cb_c = self.codebooks[c].squeeze(1)  # [K, in_group_size]
                contrib = cb_c[self.codes[..., c]]   # [out_features, n_groups, in_group_size]
                w = contrib if w is None else w + contrib

        # Apply per-row scale
        scale = self.scales.view(self.out_features, 1, 1)  # [out, 1, 1]
        w = w * scale  # [out, n_groups, in_group_size]
        w = w.reshape(self.out_features, self.in_features)
        return w

    use_checkpoint: bool = False  # переключатель для экономии VRAM; вкл явно после convert

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training and any(
            p.requires_grad for p in (self.codebooks, self.scales)
        ):
            return torch.utils.checkpoint.checkpoint(
                self._fwd_impl, x, use_reentrant=False
            )
        return self._fwd_impl(x)

    def _fwd_impl(self, x: torch.Tensor) -> torch.Tensor:
        w = self.dequantize_weight()
        return F.linear(x, w, self.bias)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"num_codebooks={self.num_codebooks}, codebook_size={self.codebook_size}, "
                f"in_group_size={self.in_group_size}")


def freeze_non_aqlm(model: nn.Module) -> None:
    """Заморозить все параметры, КРОМЕ принадлежащих TrainableAQLinear.

    Используется чтобы fine-tune ТОЛЬКО codebooks/scales — input embed,
    lm_head, layer norms остаются frozen (как и в upstream PV-Tuning).
    """
    for module in model.modules():
        if isinstance(module, TrainableAQLinear):
            module.codebooks.requires_grad_(True)
            module.scales.requires_grad_(True)
            if module.bias is not None:
                module.bias.requires_grad_(False)  # bias тоже frozen в PV
        else:
            for p in module.parameters(recurse=False):
                p.requires_grad_(False)


def freeze_layers_except(model: nn.Module, trainable_layer_indices: list[int]) -> None:
    """Заморозить все TrainableAQLinear, кроме принадлежащих указанным decoder layers.

    Используется для VRAM-budget: можно тренировать только подмножество слоёв.
    Индексы — это `model.layers.{i}` в HF-конвенции.
    """
    indices_set = set(trainable_layer_indices)
    for name, mod in model.named_modules():
        if isinstance(mod, TrainableAQLinear):
            # Извлекаем индекс decoder-layer из имени типа 'model.layers.5.self_attn.q_proj'
            parts = name.split(".")
            layer_idx = None
            for i, part in enumerate(parts):
                if part == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                    layer_idx = int(parts[i + 1])
                    break
            trainable = layer_idx is not None and layer_idx in indices_set
            mod.codebooks.requires_grad_(trainable)
            mod.scales.requires_grad_(trainable)


def convert_aqlm_model_to_trainable(model: nn.Module) -> tuple[nn.Module, list[str]]:
    """In-place заменить все QuantizedLinear на TrainableAQLinear.

    Возвращает (model, list_of_replaced_module_names).
    """
    replaced: list[str] = []
    # Соберём список (parent, attr_name, qlin_obj)
    to_replace: list[tuple[nn.Module, str, nn.Module]] = []
    for parent_name, parent in model.named_modules():
        for attr_name, child in list(parent.named_children()):
            if type(child).__name__ == "QuantizedLinear":
                full = f"{parent_name}.{attr_name}" if parent_name else attr_name
                to_replace.append((parent, attr_name, child))
                replaced.append(full)
    import gc
    for parent, attr_name, qlin in to_replace:
        new_mod = TrainableAQLinear.from_quantized(qlin)
        setattr(parent, attr_name, new_mod)
        del qlin
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # По умолчанию включаем gradient checkpointing в TrainableAQLinear:
    # на 8 GB VRAM без него OOM на любой нетривиальной seqlen.
    for m in model.modules():
        if isinstance(m, TrainableAQLinear):
            m.use_checkpoint = True
    return model, replaced
