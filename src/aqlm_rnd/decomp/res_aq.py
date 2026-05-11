"""ResAQLinear: AQLM linear + low-rank residual `U V^T`.

Идея: W = AQ(W) + U V^T, где U V^T — trainable low-rank correction.
Codebooks остаются frozen — только UV trainable.

Bit-budget overhead: для in=out=d, rank=r: extra 2dr params @ bf16.
Для Phi-3-mini d=3072, r=32: 197K params × 2B = 0.4 MB per module.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResAQLinear(nn.Module):
    """Wrap any Linear-like module и добавить low-rank residual."""

    def __init__(self, base: nn.Module, in_features: int, out_features: int,
                 rank: int = 32, init_scale: float = 0.01,
                 device="cuda", dtype=torch.bfloat16):
        super().__init__()
        self.base = base  # frozen AQLM module
        self.rank = rank
        self.in_features = in_features
        self.out_features = out_features

        # U: [out_features, rank], V: [rank, in_features]
        self.U = nn.Parameter(
            torch.randn(out_features, rank, device=device, dtype=dtype) * init_scale
        )
        self.V = nn.Parameter(
            torch.randn(rank, in_features, device=device, dtype=dtype) * init_scale
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        # Low-rank: (x @ V.T) @ U.T
        # x: [..., in], V.T: [in, rank] → [..., rank] @ U.T [rank, out] → [..., out]
        res = (x @ self.V.T) @ self.U.T
        return base_out + res

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, rank={self.rank}"


def wrap_quantized_with_res_aq(
    model: nn.Module,
    rank: int = 32,
    init_scale: float = 0.01,
    target_class_name: str = "QuantizedLinear",
) -> tuple[nn.Module, list[str]]:
    """Заменить QuantizedLinear на ResAQLinear (с frozen base)."""
    wrapped: list[str] = []
    to_wrap = []
    for parent_name, parent in model.named_modules():
        for attr_name, child in list(parent.named_children()):
            if type(child).__name__ == target_class_name:
                full = f"{parent_name}.{attr_name}" if parent_name else attr_name
                to_wrap.append((parent, attr_name, child))
                wrapped.append(full)

    device = next(model.parameters()).device

    for parent, attr_name, qlin in to_wrap:
        # base frozen — отключим grad
        for p in qlin.parameters():
            p.requires_grad_(False)
        new_mod = ResAQLinear(
            base=qlin,
            in_features=qlin.in_features,
            out_features=qlin.out_features,
            rank=rank,
            init_scale=init_scale,
            device=device,
            dtype=torch.bfloat16,
        )
        setattr(parent, attr_name, new_mod)
    return model, wrapped


def freeze_non_res_aq(model: nn.Module) -> None:
    """Заморозить всё, кроме U/V ResAQLinear."""
    for module in model.modules():
        if isinstance(module, ResAQLinear):
            module.U.requires_grad_(True)
            module.V.requires_grad_(True)
        else:
            for p in module.parameters(recurse=False):
                p.requires_grad_(False)
