"""Randomized Hadamard Transform — pure PyTorch implementation.

Используется для Phase 2 AQ#: pre-rotation весов и активаций для
incoherence processing (как в QuIP#/QuaRot).

Контракт:
  - works for any d (через padding до ближайшего 2^k)
  - differentiable (used in train где нужно)
  - deterministic для одинаковых seed-ов
"""
from __future__ import annotations

import math

import torch


def random_diagonal_sign(d: int, seed: int, device="cuda", dtype=torch.bfloat16) -> torch.Tensor:
    """Diagonal sign matrix D ∈ {−1, +1}^d (диагональ как 1D tensor)."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    signs = torch.randint(0, 2, (d,), generator=g, dtype=torch.int8) * 2 - 1
    return signs.to(device=device, dtype=dtype)


def _next_power_of_2(n: int) -> int:
    return 1 if n <= 1 else 2 ** math.ceil(math.log2(n))


def fwht(x: torch.Tensor) -> torch.Tensor:
    """Fast Walsh-Hadamard Transform по последней размерности.

    Работает для произвольной длины — паддит до 2^k и обрезает.
    Нормализация 1/√d делается ОДИН раз в конце.
    """
    d_orig = x.shape[-1]
    d = _next_power_of_2(d_orig)
    if d != d_orig:
        x = torch.nn.functional.pad(x, (0, d - d_orig))

    # Reshape to apply FHT iteratively
    h = 1
    while h < d:
        # split last dim в группы по 2h
        x = x.view(*x.shape[:-1], -1, 2, h)
        a = x[..., 0, :]
        b = x[..., 1, :]
        x = torch.stack([a + b, a - b], dim=-2)
        x = x.flatten(-3)
        h *= 2
    x = x / math.sqrt(d_orig)  # норма по фактической длине

    if d != d_orig:
        x = x[..., :d_orig]
    return x


def rht_forward(x: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Randomized Hadamard transform: y = (1/√d) H · D · x, где D = diag(signs)."""
    return fwht(x * signs)


def rht_inverse(y: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    """Обратное преобразование. H ортогональна и симметрична, D inv = D."""
    return fwht(y) * signs


# Утилита: применить RHT к матрице по обеим осям
def rht_matrix(W: torch.Tensor, signs_L: torch.Tensor, signs_R: torch.Tensor) -> torch.Tensor:
    """W_rotated = H_L D_L W D_R H_R = RHT_L(W).T где RHT по rows и cols.

    Возвращает W_rotated того же shape что W [out, in].
    """
    # Сначала по столбцам: W @ D_R, потом FHT_R = W_norm
    W = W * signs_R.view(1, -1)        # apply D_R: scale columns
    W = fwht(W)                          # FHT row-wise (последняя dim)
    # Теперь по строкам: D_L @ W
    W = W * signs_L.view(-1, 1)        # apply D_L: scale rows
    W = fwht(W.T).T                      # FHT col-wise
    return W
