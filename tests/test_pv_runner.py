"""Тесты monkey-patch механизма (не запускают finetune.main() — это тяжёлая интеграция)."""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqlm_rnd.losses.kd import KDPVLossConfig
from aqlm_rnd.pv_patch.runner import (
    _GLOBAL,
    _patched_compute_loss_on_batch,
    get_metrics_log,
    install_kd_patch,
    reset_metrics_log,
    set_kd_config,
)


class FakeOutput:
    def __init__(self, logits, hidden_states=None):
        self.logits = logits
        self.hidden_states = hidden_states


class FakeLM(nn.Module):
    def __init__(self, vocab=64, hidden=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layer = nn.Linear(hidden, hidden)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, input_ids=None, output_hidden_states=False, return_dict=True, **kwargs):
        # принимаем **kwargs т.к. upstream может передать labels, attention_mask etc
        if input_ids is None and "input_ids" in kwargs:
            input_ids = kwargs["input_ids"]
        h = self.embed(input_ids)
        h2 = torch.relu(self.layer(h)) + h
        logits = self.head(h2)
        if output_hidden_states:
            return FakeOutput(logits, (h, h2))
        return FakeOutput(logits)


def test_patched_loss_signature_matches_upstream():
    """Проверяем что adapter принимает upstream-сигнатуру."""
    config = KDPVLossConfig(forward_kl_weight=1.0)
    set_kd_config(config)
    reset_metrics_log()

    student = FakeLM()
    teacher = FakeLM()
    batch = {"input_ids": torch.randint(0, 64, (2, 16))}

    loss = _patched_compute_loss_on_batch(
        batch,
        teacher,
        student,
        amp_dtype=None,
        max_tokens_per_chunk=None,
    )
    assert torch.isfinite(loss).item()
    loss.backward()
    assert any(p.grad is not None for p in student.parameters())

    log = get_metrics_log()
    assert len(log) == 1
    assert "loss/total" in log[0]


def test_install_kd_patch_overrides_upstream_function():
    """Symbolic check: после install_kd_patch объект finetune.compute_loss_on_batch заменён."""
    config = KDPVLossConfig(forward_kl_weight=1.0)

    # Делаем минимальный фейк-модуль "finetune" в sys.modules, чтобы install_kd_patch его нашёл
    import types
    fake_finetune = types.ModuleType("finetune")
    def original_loss(batch, teacher, student, *, amp_dtype, max_tokens_per_chunk):
        return torch.tensor(0.0)
    fake_finetune.compute_loss_on_batch = original_loss
    sys.modules["finetune"] = fake_finetune

    install_kd_patch(config)
    assert fake_finetune.compute_loss_on_batch is _patched_compute_loss_on_batch
    assert _GLOBAL["config"] is config

    # cleanup
    del sys.modules["finetune"]


def test_metrics_accumulation():
    config = KDPVLossConfig(forward_kl_weight=0.5, reverse_kl_weight=0.5)
    set_kd_config(config)
    reset_metrics_log()

    student = FakeLM()
    teacher = FakeLM()
    for _ in range(3):
        _patched_compute_loss_on_batch(
            {"input_ids": torch.randint(0, 64, (2, 16))},
            teacher, student,
            amp_dtype=None, max_tokens_per_chunk=None,
        )
    log = get_metrics_log()
    assert len(log) == 3
    for record in log:
        assert "loss/forward_kl" in record
        assert "loss/reverse_kl" in record


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
