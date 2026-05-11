"""Wrapper для FP-teacher модели с CPU-offload.

Используется когда teacher-cache недоступен (on-the-fly distillation,
on-policy KD на student-generations). В Phase 1 основной путь —
pre-computed cache; teacher wrapper нужен для on-policy эксперимента.

Стратегия 8 ГБ:
  - модель грузится с device_map='cpu' или 'auto' (offload через accelerate)
  - forward слоями: batch перебрасывается на GPU вместе с текущим слоем
  - для маленьких моделей (≤2 ГБ FP16) можно держать целиком на GPU,
    если student квантован и активаций умеренно

Класс намеренно простой — без FSDP, без gradient (teacher всегда no_grad).
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Sequence

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel


class TeacherWrapper:
    """No-grad обёртка вокруг FP-teacher с опциональным CPU-offload."""

    def __init__(
        self,
        model_id_or_path: str,
        dtype: torch.dtype = torch.bfloat16,
        device: str | torch.device = "cuda",
        offload: bool = False,
        attn_implementation: str = "eager",
    ):
        self.model_id = model_id_or_path
        self.dtype = dtype
        self.device = torch.device(device)
        self.offload = offload

        device_map = "cpu" if offload else device
        self.model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
            model_id_or_path,
            torch_dtype=dtype,
            device_map=device_map,
            low_cpu_mem_usage=True,
            attn_implementation=attn_implementation,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id_or_path, use_fast=True)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        return_hidden_layers: Sequence[int] | None = None,
        return_logits: bool = True,
        return_topk: int = 0,
    ) -> dict:
        """Forward с опциональным извлечением hidden states / top-k logits.

        return_hidden_layers: индексы в (embed, block_1, ..., block_N) → возвращаем hidden_states[i].
        return_topk: если >0, возвращает только top-k logits (values + indices), экономит память.
        """
        # Если offload — двигаем input на CPU, иначе на device модели
        if self.offload:
            ids = input_ids.cpu()
        else:
            ids = input_ids.to(self.device)
        out = self.model(
            ids,
            output_hidden_states=return_hidden_layers is not None,
            return_dict=True,
        )
        result: dict[str, torch.Tensor | None] = {}

        if return_topk > 0:
            topk = torch.topk(out.logits, return_topk, dim=-1)
            result["topk_values"] = topk.values.to(self.device, dtype=self.dtype)
            result["topk_indices"] = topk.indices.to(self.device, dtype=torch.int32)
            result["logits"] = None
        elif return_logits:
            result["logits"] = out.logits.to(self.device, dtype=self.dtype)
            result["topk_values"] = None
            result["topk_indices"] = None
        else:
            result["logits"] = None
            result["topk_values"] = None
            result["topk_indices"] = None

        if return_hidden_layers is not None:
            result["hidden_states"] = tuple(
                out.hidden_states[i].to(self.device, dtype=self.dtype)
                for i in return_hidden_layers
            )
        return result

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, **gen_kwargs) -> torch.Tensor:
        """On-policy generation для sequence-level KD."""
        if self.offload:
            ids = input_ids.cpu()
        else:
            ids = input_ids.to(self.device)
        out = self.model.generate(ids, **gen_kwargs)
        return out.to(self.device)
