"""Интеграционный тест compute_kd_loss_on_batch с мок-student/teacher.

Не использует AQLM upstream — проверяет правильность подключения KD-loss-ов
к произвольному nn.Module со стандартным HF-выходом (.logits, .hidden_states).
"""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqlm_rnd.losses.cache import TeacherBatch
from aqlm_rnd.losses.kd import KDPVLossConfig
from aqlm_rnd.pv_patch.loss import compute_kd_loss_on_batch


class FakeOutput:
    def __init__(self, logits, hidden_states=None):
        self.logits = logits
        self.hidden_states = hidden_states


class FakeLM(nn.Module):
    """Мини-LM: embedding → N линейных слоёв → lm_head. Выдаёт HF-стиль output."""
    def __init__(self, vocab=64, hidden=32, n_layers=4):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_layers)])
        self.head = nn.Linear(hidden, vocab)
        self.n_layers = n_layers

    def forward(self, input_ids, output_hidden_states=False, return_dict=True):
        h = self.embed(input_ids)
        hiddens = [h]
        for layer in self.layers:
            h = torch.relu(layer(h)) + h
            hiddens.append(h)
        logits = self.head(h)
        if output_hidden_states:
            return FakeOutput(logits, tuple(hiddens))
        return FakeOutput(logits)


def test_pv_patch_online_forward_kl():
    B, T = 2, 16
    student = FakeLM()
    teacher = FakeLM()
    input_ids = torch.randint(0, 64, (B, T))
    batch = {"input_ids": input_ids}
    cfg = KDPVLossConfig(forward_kl_weight=1.0)
    loss, metrics = compute_kd_loss_on_batch(
        batch, student, teacher_model=teacher, config=cfg,
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    assert any(p.grad is not None for p in student.parameters())
    assert "loss/forward_kl" in metrics
    assert "loss/total" in metrics


def test_pv_patch_online_mixed_components():
    student = FakeLM()
    teacher = FakeLM()
    batch = {"input_ids": torch.randint(0, 64, (2, 16))}
    cfg = KDPVLossConfig(
        forward_kl_weight=0.6,
        reverse_kl_weight=0.3,
        feature_kd_weight=0.1,
        feature_metric="norm_mse",
    )
    feature_layers = [1, 2, 4]  # из 5 hidden states (embed + 4 blocks)
    loss, metrics = compute_kd_loss_on_batch(
        batch, student, teacher_model=teacher, config=cfg, feature_layers=feature_layers,
    )
    loss.backward()
    assert "loss/forward_kl" in metrics
    assert "loss/reverse_kl" in metrics
    assert "loss/feature_kd" in metrics


def test_pv_patch_cache_mode_topk():
    B, T, V, K = 2, 16, 64, 8
    student = FakeLM(vocab=V)
    batch = {"input_ids": torch.randint(0, V, (B, T))}
    cache = TeacherBatch(
        input_ids=batch["input_ids"],
        topk_values=torch.randn(B, T, K).to(torch.bfloat16),
        topk_indices=torch.randint(0, V, (B, T, K)).to(torch.int32),
    )
    cfg = KDPVLossConfig(forward_kl_weight=1.0)
    loss, metrics = compute_kd_loss_on_batch(
        batch, student, teacher_signals=cache, config=cfg,
    )
    loss.backward()
    assert "loss/forward_kl" in metrics


def test_pv_patch_topk_rejects_reverse_kl():
    """reverse-KL поверх truncated top-k некорректен и должен быть отвергнут."""
    student = FakeLM()
    cache = TeacherBatch(
        input_ids=torch.randint(0, 64, (2, 16)),
        topk_values=torch.randn(2, 16, 8).to(torch.bfloat16),
        topk_indices=torch.randint(0, 64, (2, 16, 8)).to(torch.int32),
    )
    cfg = KDPVLossConfig(forward_kl_weight=0.5, reverse_kl_weight=0.5)
    with pytest.raises(ValueError, match="reverse-KL.*top-k"):
        compute_kd_loss_on_batch(
            {"input_ids": cache.input_ids}, student,
            teacher_signals=cache, config=cfg,
        )


def test_pv_patch_cache_mode_full_logits_with_features():
    B, T, V, H = 2, 16, 64, 32
    n_hidden = 5  # FakeLM: embed + 4 blocks
    student = FakeLM(vocab=V, hidden=H, n_layers=4)
    cache = TeacherBatch(
        input_ids=torch.randint(0, V, (B, T)),
        logits=torch.randn(B, T, V).to(torch.bfloat16),
        hidden_states=torch.randn(n_hidden, B, T, H).to(torch.bfloat16),
    )
    cfg = KDPVLossConfig(
        forward_kl_weight=0.7,
        reverse_kl_weight=0.2,
        feature_kd_weight=0.1,
    )
    loss, metrics = compute_kd_loss_on_batch(
        {"input_ids": cache.input_ids}, student,
        teacher_signals=cache, config=cfg, feature_layers=[1, 2, 4],
    )
    loss.backward()
    assert all(k in metrics for k in ["loss/forward_kl", "loss/reverse_kl", "loss/feature_kd"])


def test_pv_patch_grad_flows_to_all_student_params():
    student = FakeLM()
    teacher = FakeLM()
    cfg = KDPVLossConfig(forward_kl_weight=1.0)
    loss, _ = compute_kd_loss_on_batch(
        {"input_ids": torch.randint(0, 64, (2, 16))},
        student, teacher_model=teacher, config=cfg,
    )
    loss.backward()
    none_count = sum(1 for p in student.parameters() if p.grad is None)
    assert none_count == 0, f"{none_count} student params без grad"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
