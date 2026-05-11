"""Тесты TrainableAQLinear.

Не зависят от реальной AQLM-модели — используем синтетику с теми же формами,
что и у aqlm-hf слоёв.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqlm_rnd.quant.trainable_linear import TrainableAQLinear, convert_aqlm_model_to_trainable


def _make_fake_qlin(out_features=64, in_features=32, num_codebooks=1, in_group_size=8, codebook_size=256, bias=False):
    """Возвращает объект совместимый с TrainableAQLinear.from_quantized."""
    n_groups = in_features // in_group_size
    class FakeQLin:
        pass
    q = FakeQLin()
    q.codebooks = torch.randn(num_codebooks, codebook_size, 1, in_group_size).to(torch.bfloat16)
    q.codes = torch.randint(0, codebook_size, (out_features, n_groups, num_codebooks)).to(torch.int16)
    q.scales = torch.randn(out_features, 1, 1, 1).to(torch.bfloat16) * 0.1
    q.bias = (torch.randn(out_features).to(torch.bfloat16) if bias else None)
    q.in_features = in_features
    q.out_features = out_features
    q.in_group_size = in_group_size
    q.num_codebooks = num_codebooks
    return q


def test_from_quantized_basic():
    q = _make_fake_qlin()
    t = TrainableAQLinear.from_quantized(q)
    assert t.in_features == 32
    assert t.out_features == 64
    assert t.codebooks.requires_grad
    assert t.scales.requires_grad
    # codes — buffer, не parameter
    assert "codes" in dict(t.named_buffers())


def test_dequantize_shape():
    q = _make_fake_qlin(out_features=64, in_features=32)
    t = TrainableAQLinear.from_quantized(q)
    w = t.dequantize_weight()
    assert w.shape == (64, 32)


def test_forward_shape_and_dtype():
    q = _make_fake_qlin(out_features=64, in_features=32)
    t = TrainableAQLinear.from_quantized(q)
    x = torch.randn(2, 16, 32).to(torch.bfloat16)
    y = t(x)
    assert y.shape == (2, 16, 64)
    assert y.dtype == torch.bfloat16


def test_forward_with_bias():
    q = _make_fake_qlin(bias=True)
    t = TrainableAQLinear.from_quantized(q)
    y = t(torch.randn(2, 32).to(torch.bfloat16))
    assert y.shape == (2, 64)


def test_grad_flow_to_codebooks_and_scales():
    """Главное: gradients ДОХОДЯТ до codebooks и scales через ручной dequantize."""
    q = _make_fake_qlin()
    t = TrainableAQLinear.from_quantized(q)
    x = torch.randn(4, 32, requires_grad=False).to(torch.bfloat16)
    y = t(x)
    loss = y.float().mean()
    loss.backward()
    assert t.codebooks.grad is not None
    assert t.scales.grad is not None
    assert torch.isfinite(t.codebooks.grad).all()
    assert torch.isfinite(t.scales.grad).all()
    # codes — buffer, grad не нужен (V-tuning)
    assert not hasattr(t.codes, "grad") or t.codes.grad is None


def test_codes_int16_unsigned_handling():
    """codes хранятся как int16 (диапазон -32768..32767), но трактуются как uint16.
    После преобразования в long должны попадать в [0, codebook_size)."""
    q = _make_fake_qlin(codebook_size=65536, in_features=32, in_group_size=8)
    # n_groups = 32/8 = 4. Заполняем codes значениями, требующими unsigned-обработки
    raw = torch.tensor([0, 1, -32768, -1], dtype=torch.int16)  # [4]
    q.codes = raw.view(1, 4, 1).expand(64, 4, 1).contiguous()  # [out=64, n_groups=4, ncodebooks=1]
    q.scales = torch.randn(64, 1, 1, 1).to(torch.bfloat16)
    t = TrainableAQLinear.from_quantized(q)
    # После unsigned обработки: -32768 → 32768, -1 → 65535
    assert t.codes.min().item() >= 0
    assert t.codes.max().item() < 65536
    # Проверим конкретные значения
    assert t.codes[0, 0, 0].item() == 0
    assert t.codes[0, 1, 0].item() == 1
    assert t.codes[0, 2, 0].item() == 32768  # -32768 unsigned
    assert t.codes[0, 3, 0].item() == 65535  # -1 unsigned


def test_multi_codebook_sum():
    """num_codebooks=2: вклад складывается."""
    q = _make_fake_qlin(num_codebooks=2, codebook_size=128)
    t = TrainableAQLinear.from_quantized(q)
    w = t.dequantize_weight()
    assert w.shape == (q.out_features, q.in_features)
    # Ещё grad-test
    y = t(torch.randn(2, q.in_features).to(torch.bfloat16))
    y.float().mean().backward()
    assert t.codebooks.grad is not None and t.codebooks.grad.abs().sum() > 0


def test_convert_model_replaces_inplace():
    """Минимальный nn.Module с QuantizedLinear-подобным субмодулем."""
    class QuantizedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            q = _make_fake_qlin()
            self.codebooks = q.codebooks
            self.codes = q.codes
            self.scales = q.scales
            self.bias = q.bias
            self.in_features = q.in_features
            self.out_features = q.out_features
            self.in_group_size = q.in_group_size
            self.num_codebooks = q.num_codebooks

    class FakeLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = QuantizedLinear()
            self.linear = nn.Linear(64, 16)

    m = FakeLM()
    _, replaced = convert_aqlm_model_to_trainable(m)
    assert "proj" in replaced
    assert isinstance(m.proj, TrainableAQLinear)
    assert isinstance(m.linear, nn.Linear)  # не тронут


def test_train_step_changes_codebooks():
    """Микро-train: один step optimizer.step() меняет codebooks."""
    q = _make_fake_qlin()
    t = TrainableAQLinear.from_quantized(q)
    cb_before = t.codebooks.detach().clone()

    opt = torch.optim.AdamW([t.codebooks, t.scales], lr=1e-2)
    x = torch.randn(4, 32).to(torch.bfloat16)
    target = torch.randn(4, 64).to(torch.bfloat16)
    for _ in range(3):
        y = t(x)
        loss = (y - target).float().pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    cb_after = t.codebooks.detach()
    assert not torch.allclose(cb_before, cb_after, atol=1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
