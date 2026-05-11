"""Unit-тесты KD-PV+ loss-функций на synthetic data.

Не требует загрузки моделей или GPU — быстрая проверка корректности
формул, форм тензоров, gradient-flow и согласованности с torch reference.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqlm_rnd.losses.kd import (
    KDPVLossConfig,
    combined_kd_loss,
    feature_kd_loss,
    forward_kl_loss,
    mixed_kl_loss,
    reverse_kl_loss,
    topk_kl_loss,
)


# ---------- shapes & basic sanity ----------

def test_forward_kl_shape_and_grad():
    B, T, V = 2, 16, 100
    s = torch.randn(B, T, V, requires_grad=True)
    t = torch.randn(B, T, V)
    loss = forward_kl_loss(s, t)
    assert loss.ndim == 0
    loss.backward()
    assert s.grad is not None
    assert torch.isfinite(s.grad).all()


def test_forward_kl_matches_manual_formula():
    """Forward-KL: KL(p_s || p_t) = Σ p_s · (log p_s − log p_t).

    Это НЕ совпадает с upstream compute_kl_divergence_loss_values:
    upstream использует F.kl_div(input=s_lp, target=t_lp) который семантически
    даёт KL(p_t || p_s) (reverse-KL). См. test_upstream_is_reverse_kl ниже.
    """
    B, T, V = 2, 8, 50
    s = torch.randn(B, T, V)
    t = torch.randn(B, T, V)

    our = forward_kl_loss(s, t, temperature=1.0)

    s_p = F.softmax(s, dim=-1)
    s_lp = F.log_softmax(s, dim=-1)
    t_lp = F.log_softmax(t, dim=-1)
    manual_fwd = (s_p * (s_lp - t_lp)).sum(-1).mean()

    assert torch.allclose(our, manual_fwd, atol=1e-5), f"our={our.item()}, manual={manual_fwd.item()}"


def test_upstream_kl_is_reverse_kl():
    """Воспроизводим upstream код 1-в-1 и сверяем с reverse_kl_loss."""
    from aqlm_rnd.losses.kd import upstream_kl_loss
    B, T, V = 2, 8, 50
    s = torch.randn(B, T, V)
    t = torch.randn(B, T, V)
    up = upstream_kl_loss(s, t).item()
    rev = reverse_kl_loss(s, t).item()
    # eps в reverse_kl_loss даёт небольшое расхождение от exact upstream
    assert abs(up - rev) < 1e-3, f"upstream={up}, reverse={rev}"


def test_forward_and_reverse_kl_differ():
    """Sanity: forward != reverse для несимметричных распределений."""
    s = torch.randn(2, 4, 10)
    t = torch.randn(2, 4, 10) * 3.0
    fwd = forward_kl_loss(s, t).item()
    rev = reverse_kl_loss(s, t).item()
    assert abs(fwd - rev) > 1e-2, f"fwd={fwd}, rev={rev}"


def test_forward_kl_zero_when_identical():
    s = torch.randn(2, 4, 10)
    loss = forward_kl_loss(s, s)
    assert loss.abs().item() < 1e-6


def test_reverse_kl_zero_when_identical():
    s = torch.randn(2, 4, 10)
    loss = reverse_kl_loss(s, s)
    assert loss.abs().item() < 1e-4  # eps в reverse делает не точно ноль


def test_kl_nonnegativity():
    """Все KL-варианты неотрицательны."""
    s = torch.randn(2, 4, 10)
    t = torch.randn(2, 4, 10) * 2.0
    assert forward_kl_loss(s, t).item() >= -1e-6
    assert reverse_kl_loss(s, t).item() >= -1e-6


def test_mixed_kl_extremes():
    s = torch.randn(2, 4, 10)
    t = torch.randn(2, 4, 10)
    mix_1 = mixed_kl_loss(s, t, alpha=1.0).item()
    mix_0 = mixed_kl_loss(s, t, alpha=0.0).item()
    assert abs(mix_1 - forward_kl_loss(s, t).item()) < 1e-5
    assert abs(mix_0 - reverse_kl_loss(s, t).item()) < 1e-5


def test_mixed_kl_grad_for_alpha_in_between():
    s = torch.randn(2, 4, 10, requires_grad=True)
    t = torch.randn(2, 4, 10)
    loss = mixed_kl_loss(s, t, alpha=0.5)
    loss.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()


# ---------- temperature ----------

def test_temperature_scales_loss():
    s = torch.randn(2, 4, 10)
    t = torch.randn(2, 4, 10)
    base = forward_kl_loss(s, t, temperature=1.0).item()
    hot = forward_kl_loss(s, t, temperature=4.0).item()
    # При T>1 распределения сглаживаются → loss обычно меньше per-token,
    # но множитель T^2 в Hinton-KD компенсирует → не должен взорваться.
    assert hot > 0
    assert hot < base * 16  # T^2 = 16, sanity bound


# ---------- topk-KL ----------

def test_topk_kl_approximates_full_kl_when_k_large():
    """При K=V top-k KL = full forward-KL."""
    B, T, V = 1, 4, 20
    s = torch.randn(B, T, V)
    t = torch.randn(B, T, V)

    K = V
    vals, idx = torch.topk(t, K, dim=-1)
    topk = topk_kl_loss(s, vals, idx).item()
    full = forward_kl_loss(s, t).item()
    # Те же top-K тензоры, разные softmax-нормализации; должны быть близки
    assert abs(topk - full) < 0.1, f"topk={topk}, full={full}"


def test_topk_kl_shape():
    B, T, V, K = 2, 8, 100, 16
    s = torch.randn(B, T, V, requires_grad=True)
    vals = torch.randn(B, T, K)
    idx = torch.randint(0, V, (B, T, K))
    loss = topk_kl_loss(s, vals, idx)
    assert loss.ndim == 0
    loss.backward()
    assert s.grad is not None


# ---------- feature-KD ----------

@pytest.mark.parametrize("metric", ["mse", "cosine", "norm_mse"])
def test_feature_kd_zero_when_identical(metric):
    h = [torch.randn(2, 4, 16) for _ in range(3)]
    loss = feature_kd_loss(h, h, metric=metric)
    assert loss.abs().item() < 1e-4


def test_feature_kd_grad_flow():
    s = [torch.randn(2, 4, 16, requires_grad=True) for _ in range(3)]
    t = [torch.randn(2, 4, 16) for _ in range(3)]
    loss = feature_kd_loss(s, t, metric="norm_mse")
    loss.backward()
    for x in s:
        assert x.grad is not None and torch.isfinite(x.grad).all()


def test_feature_kd_weights_applied():
    s = [torch.randn(2, 4, 16) for _ in range(3)]
    t = [torch.randn(2, 4, 16) for _ in range(3)]
    eq = feature_kd_loss(s, t, layer_weights=[1.0, 1.0, 1.0]).item()
    last_only = feature_kd_loss(s, t, layer_weights=[0.0, 0.0, 1.0]).item()
    assert eq != last_only


# ---------- combined ----------

def test_combined_loss_only_forward_kl_matches_baseline():
    """β=γ=δ=0, α=1 → combined = forward_kl_loss alone."""
    B, T, V = 2, 8, 50
    s = torch.randn(B, T, V, requires_grad=True)
    t = torch.randn(B, T, V)
    cfg = KDPVLossConfig(forward_kl_weight=1.0)
    loss, metrics = combined_kd_loss(s, t, None, None, cfg)
    ref = forward_kl_loss(s, t)
    assert torch.allclose(loss, ref, atol=1e-6)
    assert "loss/forward_kl" in metrics
    assert "loss/total" in metrics


def test_combined_loss_multicomponent():
    B, T, V, H = 2, 8, 50, 32
    s_logits = torch.randn(B, T, V, requires_grad=True)
    t_logits = torch.randn(B, T, V)
    s_h = [torch.randn(B, T, H, requires_grad=True) for _ in range(3)]
    t_h = [torch.randn(B, T, H) for _ in range(3)]
    cfg = KDPVLossConfig(
        forward_kl_weight=0.7,
        reverse_kl_weight=0.2,
        feature_kd_weight=0.1,
    )
    loss, metrics = combined_kd_loss(s_logits, t_logits, s_h, t_h, cfg)
    loss.backward()
    assert torch.isfinite(loss).item()
    assert all(k in metrics for k in ["loss/forward_kl", "loss/reverse_kl", "loss/feature_kd", "loss/total"])
    assert s_logits.grad is not None


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(pytest.main([__file__, "-v"]))
