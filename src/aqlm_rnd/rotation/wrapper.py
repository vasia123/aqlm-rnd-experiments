"""HadamardWrapper: оборачивает AQLM-QuantizedLinear в pre/post Hadamard rotation.

Назначение (Variant A из docs/14_phase2_plan.md):
  Применить рандомизированное Hadamard преобразование к weights уже квантованной
  модели и оценить эффект на PPL — БЕЗ переквантования и БЕЗ tuning.

Это null-hypothesis тест: проверим что rotation ухудшает результат (codebooks
обучены под non-rotated W). Это будет baseline для Phase 2 Variant B (rotation + V-tune).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .rht import fwht, random_diagonal_sign


class HadamardWrapper(nn.Module):
    """Обёртка вокруг любого Linear-style модуля с pre/post RHT.

    Forward:
        y = H_L^T · (Q( W̃ ) · ( H_R · D_R · x ))   где W̃ — оригинал, D_R на входе

    Но мы НЕ модифицируем Q(W) — codebooks остаются как есть. Применяем
    rotation только к activations (input и output):
        x' = (1/√d_in) · H · (D_R ⊙ x)
        y' = base(x')
        y  = (D_L ⊙ ((1/√d_out) · H · y'))   (inverse rotation)

    Это эквивалентно: y = D_L H base(H D_R x) — НЕ paper-AQ#, а activation rotation
    которая преобразует output как D_L H · base · H D_R. Если base = W·x, то выход
    эквивалентен (D_L · H · W · H · D_R) x — двусторонне RHT-преобразование W.

    Codebook остался под non-rotated W → eval должен ухудшиться (null hypothesis).
    """

    def __init__(self, base_module: nn.Module, in_features: int, out_features: int,
                 seed_in: int = 1, seed_out: int = 2,
                 device="cuda", dtype=torch.bfloat16):
        super().__init__()
        self.base = base_module
        self.register_buffer("signs_in", random_diagonal_sign(in_features, seed_in, device, dtype))
        self.register_buffer("signs_out", random_diagonal_sign(out_features, seed_out, device, dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-rotation на входе
        x_rot = fwht(x * self.signs_in)
        # Forward через оригинальный модуль
        y = self.base(x_rot)
        # Inverse rotation на выходе (Hadamard self-inverse)
        y_rot = fwht(y) * self.signs_out
        return y_rot


def wrap_all_quantized_linear(
    model: nn.Module,
    seed_base: int = 42,
    target_class_name: str = "QuantizedLinear",
) -> tuple[nn.Module, list[str]]:
    """In-place оборачивает каждый модуль указанного класса в HadamardWrapper.

    Поддерживается как QuantizedLinear (для eval), так и TrainableAQLinear (для V-tune).
    Каждому модулю даём (seed_in, seed_out) = (seed_base+2k, seed_base+2k+1).
    """
    wrapped: list[str] = []
    to_wrap: list[tuple[nn.Module, str, nn.Module]] = []
    for parent_name, parent in model.named_modules():
        for attr_name, child in list(parent.named_children()):
            if type(child).__name__ == target_class_name:
                full = f"{parent_name}.{attr_name}" if parent_name else attr_name
                to_wrap.append((parent, attr_name, child))
                wrapped.append(full)

    device = next(model.parameters()).device
    dtype = torch.bfloat16

    for k, (parent, attr_name, child) in enumerate(to_wrap):
        wrapper = HadamardWrapper(
            base_module=child,
            in_features=child.in_features,
            out_features=child.out_features,
            seed_in=seed_base + 2 * k,
            seed_out=seed_base + 2 * k + 1,
            device=device,
            dtype=dtype,
        )
        setattr(parent, attr_name, wrapper)
    return model, wrapped
