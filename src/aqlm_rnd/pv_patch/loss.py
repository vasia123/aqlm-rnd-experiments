"""KD-PV+ drop-in для `compute_loss_on_batch` из upstream finetune.py.

Поддерживает два режима получения teacher-сигналов:
  1. **cache mode** — teacher logits/hidden states взяты из TeacherCache
     (предзагружены через scripts/build_teacher_cache.py). Быстрый sweep.
  2. **online mode** — teacher_model.forward() в no_grad на лету.
     Совместим с upstream поведением.

Возвращает (loss, metrics_dict). `loss.backward()` корректен через любую
комбинацию forward/reverse/feature KD-компонентов.
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import nn

from aqlm_rnd.losses.cache import TeacherBatch
from aqlm_rnd.losses.kd import (
    KDPVLossConfig,
    feature_kd_loss,
    forward_kl_loss,
    reverse_kl_loss,
    topk_kl_loss,
)


def _student_forward(
    student_model: nn.Module,
    input_ids: torch.Tensor,
    feature_layers: Sequence[int] | None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...] | None]:
    """Student forward с опциональным извлечением hidden states по выбранным слоям."""
    out = student_model(
        input_ids,
        output_hidden_states=feature_layers is not None,
        return_dict=True,
    )
    student_logits = out.logits
    student_hiddens = None
    if feature_layers is not None:
        student_hiddens = tuple(out.hidden_states[i] for i in feature_layers)
    return student_logits, student_hiddens


def _teacher_signals(
    input_ids: torch.Tensor,
    *,
    teacher_signals: TeacherBatch | None,
    teacher_model: nn.Module | None,
    feature_layers: Sequence[int] | None,
    config: KDPVLossConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> dict:
    """Получить teacher logits (или top-k) и hidden states.

    Приоритет: cache > online.
    """
    out: dict = {}
    if teacher_signals is not None:
        # Cache mode: всё уже посчитано, только переносим на нужное устройство
        b = teacher_signals.to(device, dtype)
        out["logits"] = b.logits
        out["topk_values"] = b.topk_values
        out["topk_indices"] = b.topk_indices
        if feature_layers is not None:
            assert b.hidden_states is not None, "feature-KD требует hidden_states в cache"
            # hidden_states shape: [L+1, B, T, H]
            out["hiddens"] = tuple(b.hidden_states[i] for i in feature_layers)
        else:
            out["hiddens"] = None
        return out

    assert teacher_model is not None, "ни cache, ни online teacher не предоставлены"
    with torch.no_grad():
        t_out = teacher_model(
            input_ids,
            output_hidden_states=feature_layers is not None,
            return_dict=True,
        )
    out["logits"] = t_out.logits.to(dtype)
    out["topk_values"] = None
    out["topk_indices"] = None
    if feature_layers is not None:
        out["hiddens"] = tuple(t_out.hidden_states[i].to(dtype) for i in feature_layers)
    else:
        out["hiddens"] = None
    return out


def compute_kd_loss_on_batch(
    batch: dict,
    student_model: nn.Module,
    *,
    teacher_signals: TeacherBatch | None = None,
    teacher_model: nn.Module | None = None,
    config: KDPVLossConfig,
    feature_layers: Sequence[int] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Главная точка вызова — заменяет upstream `compute_loss_on_batch`.

    batch: словарь с 'input_ids' (как в upstream).
    student_model: квантованный (или dequantized) student. Требует grad.
    teacher_signals: pre-cached batch (приоритет).
    teacher_model: alternative — FP-teacher для online режима.
    config: KDPVLossConfig с весами компонентов.
    feature_layers: индексы layers для feature-KD; None отключает feature-KD.
    """
    input_ids = batch["input_ids"]
    device = next(student_model.parameters()).device
    dtype = next(student_model.parameters()).dtype

    # Student forward (с grad)
    s_logits, s_hiddens = _student_forward(student_model, input_ids, feature_layers)

    # Teacher signals
    t = _teacher_signals(
        input_ids,
        teacher_signals=teacher_signals,
        teacher_model=teacher_model,
        feature_layers=feature_layers,
        config=config,
        device=device,
        dtype=dtype,
    )

    components: dict[str, torch.Tensor] = {}

    # Logit-level KD
    if config.alpha > 0 or config.gamma > 0:
        if t["logits"] is not None:
            if config.alpha > 0:
                components["forward_kl"] = forward_kl_loss(
                    s_logits, t["logits"], config.temperature
                )
            if config.gamma > 0:
                components["reverse_kl"] = reverse_kl_loss(
                    s_logits, t["logits"], config.temperature
                )
        else:
            # top-k cache режим: только truncated KL
            assert t["topk_values"] is not None
            if config.alpha > 0:
                components["forward_kl"] = topk_kl_loss(
                    s_logits, t["topk_values"], t["topk_indices"].long(), config.temperature
                )
            # reverse-KL поверх top-k не определён корректно (нет teacher mass вне top-k);
            # gamma>0 в top-k режиме — error.
            if config.gamma > 0:
                raise ValueError(
                    "reverse-KL в top-k cache режиме не поддерживается: teacher distribution усечена, "
                    "Σ_topk p_t ≠ 1 → reverse-KL некорректен. Используйте full-logits cache."
                )

    # Feature-level KD
    if config.beta > 0 and feature_layers is not None:
        assert s_hiddens is not None and t["hiddens"] is not None
        components["feature_kd"] = feature_kd_loss(
            s_hiddens, t["hiddens"], metric=config.feature_metric
        )

    weights = {"forward_kl": config.alpha, "reverse_kl": config.gamma, "feature_kd": config.beta}
    total = sum(weights[name] * comp for name, comp in components.items())
    metrics = {f"loss/{name}": comp.detach().item() for name, comp in components.items()}
    metrics["loss/total"] = total.detach().item()
    return total, metrics
