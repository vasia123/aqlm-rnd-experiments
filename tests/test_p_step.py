"""Smoke-test P-step и SVD-init на синтетическом TrainableAQLinear."""
from __future__ import annotations

import pytest
import torch

from aqlm_rnd.quant.trainable_linear import TrainableAQLinear
from aqlm_rnd.quant.p_step import reassign_codes_for_module
from aqlm_rnd.decomp.res_aq import ResAQLinear


def _make_trainable_aq(out_f=16, in_f=24, K=32, g=6, M=1, device="cpu", dtype=torch.float32):
    n_groups = in_f // g
    cb = torch.randn(M, K, 1, g, dtype=dtype, device=device) * 0.5
    codes = torch.randint(0, K, (out_f, n_groups, M), dtype=torch.int16, device=device)
    scales = torch.randn(out_f, 1, 1, 1, dtype=dtype, device=device).abs() + 0.1
    bias = None
    return TrainableAQLinear(
        codebooks=cb, codes=codes, scales=scales, bias=bias,
        in_features=in_f, out_features=out_f, in_group_size=g, num_codebooks=M,
    )


def test_p_step_recovers_known_target():
    """Если W_target = dequantize_weight(оригинал) с заведомо известными codes,
    P-step должен восстановить эти codes (или эквивалентные, дающие тот же decode)."""
    torch.manual_seed(0)
    mod = _make_trainable_aq(out_f=16, in_f=24, K=32, g=6)

    # Создать "правильный" target из текущих codes
    W_target = mod.dequantize_weight().clone()

    # Сломать codes — заменить на случайные
    bad_codes = torch.randint(0, mod.codebook_size, mod.codes.shape, dtype=torch.int32)
    mod.codes.copy_(bad_codes)

    # Проверяем что W_dq != W_target теперь
    W_before = mod.dequantize_weight()
    assert (W_before - W_target).norm() > 1e-3

    # Запустить P-step
    stats = reassign_codes_for_module(mod, W_target, row_chunk=4)

    # После reassignment frob_after должно быть много меньше
    assert stats["frob_after"] < stats["frob_before"] * 0.5

    # Проверка: dequantize_weight() после ≈ W_target
    W_after = mod.dequantize_weight()
    assert (W_after - W_target).norm() < stats["frob_before"] * 0.5


def test_p_step_metrics_shape():
    torch.manual_seed(1)
    mod = _make_trainable_aq(out_f=8, in_f=12, K=16, g=4)
    W_target = torch.randn(8, 12)
    stats = reassign_codes_for_module(mod, W_target, row_chunk=2)
    assert 0.0 <= stats["changed_fraction"] <= 1.0
    assert stats["frob_after"] <= stats["frob_before"] + 1e-3  # не хуже
    assert stats["n_codes"] == 8 * (12 // 4)


def test_svd_init_uv_reduces_residual():
    """SVD-init UV должен дать ‖res - UV‖_F = ‖σ_{r+1..}‖₂ < ‖res‖_F."""
    from aqlm_rnd.decomp.svd_init import svd_init_uv

    torch.manual_seed(2)
    out_f, in_f, rank = 16, 24, 4
    base = _make_trainable_aq(out_f=out_f, in_f=in_f, K=16, g=6)
    wrap = ResAQLinear(base, in_f, out_f, rank=rank, init_scale=1e-3, device="cpu", dtype=torch.float32)

    # Fake FP teacher: создаём class-shim
    class FakeFP:
        def __init__(self, W):
            self.W = W
        def has_weight(self, name): return name == "fake"
        def get_weight(self, name): return self.W

    # Сгенерировать "FP" вес со случайным residual
    W_aqlm = base.dequantize_weight()
    target_res = torch.randn_like(W_aqlm) * 0.1
    W_fp = W_aqlm + target_res
    fp = FakeFP(W_fp)

    # Обернуть в Module чтобы svd_init обошёл .named_modules()
    import torch.nn as nn
    class Container(nn.Module):
        def __init__(self):
            super().__init__()
            self.fake = wrap

    cont = Container()
    stats = svd_init_uv(cont, fp, device="cpu", verbose=False)
    assert "fake" in stats
    # frob_after = ‖σ_{r+1..}‖₂ < frob_residual
    assert stats["fake"]["frob_residual_after"] < stats["fake"]["frob_residual"]

    # Проверка: UV ≈ top-r approx residual
    uv = wrap.U @ wrap.V
    err_after = (target_res - uv).norm().item()
    assert err_after < target_res.norm().item()
