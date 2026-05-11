"""Unit-тесты Randomized Hadamard Transform."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqlm_rnd.rotation.rht import (
    _next_power_of_2,
    fwht,
    random_diagonal_sign,
    rht_forward,
    rht_inverse,
    rht_matrix,
)


def test_next_power_of_2():
    assert _next_power_of_2(1) == 1
    assert _next_power_of_2(2) == 2
    assert _next_power_of_2(3) == 4
    assert _next_power_of_2(1024) == 1024
    assert _next_power_of_2(3072) == 4096


def test_fwht_shape():
    x = torch.randn(2, 4, 8)
    y = fwht(x)
    assert y.shape == x.shape


def test_fwht_orthogonality_for_power_of_2():
    """H^T H = I для нормализованного Hadamard на d=2^k."""
    d = 16
    x = torch.eye(d)
    y = fwht(x)
    # y has shape [d, d]; y @ y.T должно быть I
    gram = y @ y.T
    assert torch.allclose(gram, torch.eye(d), atol=1e-5)


def test_fwht_involution_for_power_of_2():
    """FHT — own inverse при правильной нормализации (для 2^k)."""
    d = 16
    x = torch.randn(4, d, dtype=torch.float64)
    y = fwht(x.float()).double()
    z = fwht(y.float()).double()
    assert torch.allclose(x, z, atol=1e-4)


def test_random_diagonal_sign():
    d = 100
    signs = random_diagonal_sign(d, seed=42, device="cpu", dtype=torch.float32)
    assert signs.shape == (d,)
    assert set(signs.unique().tolist()) <= {-1.0, 1.0}
    # Reproducible
    signs2 = random_diagonal_sign(d, seed=42, device="cpu", dtype=torch.float32)
    assert torch.equal(signs, signs2)


def test_rht_forward_inverse_round_trip():
    """RHT_inv(RHT(x)) ≈ x для произвольного x и одной D."""
    d = 32
    x = torch.randn(4, d, dtype=torch.float64)
    signs = random_diagonal_sign(d, seed=1, device="cpu", dtype=torch.float64)
    y = rht_forward(x.float(), signs.float()).double()
    z = rht_inverse(y.float(), signs.float()).double()
    assert torch.allclose(x, z, atol=1e-4)


def test_rht_preserves_norm_approximately():
    """RHT (orthogonal × diagonal sign) сохраняет L2-норму."""
    d = 64
    x = torch.randn(8, d)
    signs = random_diagonal_sign(d, seed=7, device="cpu", dtype=torch.float32)
    y = rht_forward(x, signs)
    assert torch.allclose(x.norm(dim=-1), y.norm(dim=-1), atol=1e-3)


def test_rht_makes_distribution_more_uniform():
    """Ключевое свойство RHT: outliers становятся менее экстремальными.

    Берём вектор с одним сильным outlier; после RHT max/mean(abs) должен снизиться.
    """
    d = 256
    x = torch.zeros(d)
    x[0] = 100.0  # сильный outlier
    signs = random_diagonal_sign(d, seed=0, device="cpu", dtype=torch.float32)
    y = rht_forward(x, signs)
    # Используем mean(abs) вместо std (избегаем нулевого делителя)
    max_before_ratio = x.abs().max().item() / max(x.abs().mean().item(), 1e-9)
    max_after_ratio = y.abs().max().item() / max(y.abs().mean().item(), 1e-9)
    assert max_after_ratio < max_before_ratio / 10, \
        f"max/mean reduction insufficient: {max_before_ratio:.2e} → {max_after_ratio:.2e}"


def test_rht_matrix_shape():
    out, inp = 32, 32
    W = torch.randn(out, inp)
    sL = random_diagonal_sign(out, 1, "cpu", torch.float32)
    sR = random_diagonal_sign(inp, 2, "cpu", torch.float32)
    W_rot = rht_matrix(W, sL, sR)
    assert W_rot.shape == W.shape


def test_rht_matrix_frobenius_preserved():
    """RHT_matrix сохраняет Frobenius норму (orthogonal × diagonal × orthogonal)."""
    out, inp = 16, 32
    W = torch.randn(out, inp)
    sL = random_diagonal_sign(out, 1, "cpu", torch.float32)
    sR = random_diagonal_sign(inp, 2, "cpu", torch.float32)
    W_rot = rht_matrix(W, sL, sR)
    assert torch.allclose(W.norm(), W_rot.norm(), atol=1e-4), \
        f"norm not preserved: {W.norm()} → {W_rot.norm()}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
