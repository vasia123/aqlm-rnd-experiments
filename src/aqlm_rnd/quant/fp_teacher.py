"""CPU-offload FP teacher: предоставить W_fp для каждого Linear-слоя без загрузки на GPU.

Используется для:
  - P2.1 SVD-init UV: residual = W_fp - W_aqlm
  - P1.3 P-step: target W в k-means re-assignment кодов

API:
  loader = FPTeacherLoader(model_id, dtype=torch.bfloat16)
  W = loader.get_weight("model.layers.0.self_attn.qkv_proj")   # CPU tensor
  W_gpu = W.to("cuda")
  # ... compute ...
  del W_gpu  # освободить GPU

Чтобы по списку слоёв:
  for name, mod in student.named_modules():
      if isinstance(mod, ResAQLinear):
          W_fp = loader.get_weight(name).to("cuda")
          ...
          del W_fp

Memory:
  Phi-3-mini FP в bf16 ≈ 3.8 GB на CPU (один раз)
  один слой на GPU ≈ 50 MB (3072×9216×2)
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM


class FPTeacherLoader:
    """Загружает FP-модель на CPU и предоставляет weight-tensor для произвольного nn.Linear-имени."""

    def __init__(self, model_id: str, dtype: torch.dtype = torch.bfloat16, trust_remote_code: bool = True):
        self.model_id = model_id
        self.dtype = dtype
        print(f"[FPTeacherLoader] loading {model_id} on CPU dtype={dtype}...")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
            device_map="cpu",
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self._name_to_module: dict[str, nn.Module] = {n: m for n, m in self.model.named_modules()}
        n_lin = sum(1 for m in self._name_to_module.values() if isinstance(m, nn.Linear))
        print(f"  loaded; {n_lin} Linear modules indexed")

    def has_weight(self, name: str) -> bool:
        m = self._name_to_module.get(name)
        return isinstance(m, nn.Linear)

    def get_weight(self, name: str) -> torch.Tensor:
        """Возвращает CPU-тензор веса (shared с FP-моделью — не модифицируйте in-place!).

        Чтобы безопасно отправить на GPU и потом изменять — делайте .clone() или .to("cuda").
        """
        m = self._name_to_module.get(name)
        if not isinstance(m, nn.Linear):
            raise KeyError(f"Module '{name}' is not a Linear (got {type(m).__name__})")
        return m.weight.data

    def get_bias(self, name: str) -> Optional[torch.Tensor]:
        m = self._name_to_module.get(name)
        if isinstance(m, nn.Linear) and m.bias is not None:
            return m.bias.data
        return None

    def matching_names(self, student_model: nn.Module, predicate) -> list[str]:
        """Список names в student, для которых predicate(module)=True и есть соответствующий Linear в FP teacher.

        predicate: callable(nn.Module) -> bool. Обычно `lambda m: isinstance(m, (TrainableAQLinear, ResAQLinear))`.
        """
        out = []
        for name, mod in student_model.named_modules():
            if predicate(mod) and self.has_weight(name):
                out.append(name)
        return out

    def close(self):
        del self._name_to_module
        del self.model
        import gc; gc.collect()
