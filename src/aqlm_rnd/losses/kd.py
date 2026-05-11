"""KD-PV+ loss components (Phase 1).

Расширяет upstream PV-Tuning loss (forward-KL на logits) тремя whitespace-компонентами:
  - reverse-KL (MiniLLM-style, mode-seeking — для extreme-quantization)
  - mixed forward/reverse KL
  - feature-level KD (per-block hidden state similarity)
  - top-k truncated KL для memory-efficiency

Контракт: каждая функция возвращает скалярный loss; reduction='mean' если не указано.
Никаких side-effects, не зависит от модели/среды. Тестируется на synthetic.
"""
from __future__ import annotations

from typing import Iterable, Literal, Sequence

import torch
import torch.nn.functional as F


# ---------- Logit-level KD ----------

def forward_kl_loss(
    student_logits: torch.Tensor,  # [B, T, V]
    teacher_logits: torch.Tensor,  # [B, T, V]
    temperature: float = 1.0,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Forward KL: KL(p_student || p_teacher) = Σ p_s · (log p_s − log p_t).

    Mean-seeking: студент покрывает все режимы teacher, включая редкие.

    ВНИМАНИЕ: F.kl_div(input=A, target=B) = Σ exp(B) · (B − A) = KL(p_B || p_A).
    То есть для forward-KL нужно input=teacher_lp, target=student_lp.
    Upstream `compute_kl_divergence_loss_values` использует обратный порядок —
    фактически это reverse-KL, см. docs/12_correction_pv_kd.md (addendum).
    """
    s_lp = F.log_softmax(student_logits / temperature, dim=-1)
    t_lp = F.log_softmax(teacher_logits / temperature, dim=-1)
    # KL(p_s || p_t) = Σ p_s · (log p_s − log p_t)
    # F.kl_div(input=t_lp, target=s_lp, log_target=True) = Σ p_s · (s_lp − t_lp) — корректно
    loss = F.kl_div(input=t_lp, target=s_lp, log_target=True, reduction="none").sum(-1)
    loss = loss * (temperature ** 2)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def upstream_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Воспроизведение upstream `compute_kl_divergence_loss_values` 1-в-1.

    Фактически это REVERSE-KL: KL(p_teacher || p_student). Mode-seeking.
    Используется как baseline для ablation; для семантической ясности
    предпочтительно вызывать `reverse_kl_loss` явно.
    """
    s_lp = F.log_softmax(student_logits / temperature, dim=-1)
    t_lp = F.log_softmax(teacher_logits / temperature, dim=-1)
    loss = F.kl_div(input=s_lp, target=t_lp, log_target=True, reduction="none").sum(-1)
    loss = loss * (temperature ** 2)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def reverse_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 1.0,
    reduction: Literal["mean", "sum", "none"] = "mean",
    eps: float = 1e-8,
) -> torch.Tensor:
    """Reverse KL: KL(p_teacher || p_student).

    Mode-seeking: студент концентрируется на dominant modes teacher.
    Для extreme-quantization (2-bit) — гипотеза, что лучше forward-KL,
    т.к. ёмкости не хватает на покрытие всех режимов.

    eps добавляется к student вероятностям чтобы избежать log(0) на режимах,
    которые teacher считает невозможными.
    """
    t_p = F.softmax(teacher_logits / temperature, dim=-1)
    s_lp = F.log_softmax(student_logits / temperature, dim=-1)
    # KL(t || s) = Σ t * (log t - log s) = -Σ t * log s + Σ t * log t
    t_lp = torch.log(t_p + eps)
    loss = (t_p * (t_lp - s_lp)).sum(-1) * (temperature ** 2)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def mixed_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    alpha: float = 0.5,  # alpha=1 → forward, alpha=0 → reverse
    temperature: float = 1.0,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Convex combination forward + reverse KL.

    Skew-KL family: alpha=0.5 даёт JS-подобную метрику (хотя не настоящий JSD).
    Hyperparam alpha — основной для sweep в Phase 1.
    """
    assert 0.0 <= alpha <= 1.0
    if alpha == 1.0:
        return forward_kl_loss(student_logits, teacher_logits, temperature, reduction)
    if alpha == 0.0:
        return reverse_kl_loss(student_logits, teacher_logits, temperature, reduction)
    fwd = forward_kl_loss(student_logits, teacher_logits, temperature, reduction="none")
    rev = reverse_kl_loss(student_logits, teacher_logits, temperature, reduction="none")
    loss = alpha * fwd + (1 - alpha) * rev
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


def topk_kl_loss(
    student_logits: torch.Tensor,
    teacher_topk_values: torch.Tensor,   # [B, T, K] — top-k logits из teacher
    teacher_topk_indices: torch.Tensor,  # [B, T, K] — индексы в vocab
    temperature: float = 1.0,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Truncated forward-KL по top-k токенам teacher-distribution.

    Используется когда teacher logits закэшированы только в top-k форме
    (см. build_teacher_cache.py с --topk-logits 128). Экономит x100 диск
    при < 2% потерь в gradient quality (эмпирически на LLM-distillation).

    Нормализация teacher: softmax(top-k logits) — pseudo-distribution.
    """
    # Top-k softmax: distribution на K токенах
    t_lp_topk = F.log_softmax(teacher_topk_values / temperature, dim=-1)  # [B,T,K]
    # Gather student logits по тем же индексам
    s_logits_topk = torch.gather(student_logits / temperature, dim=-1, index=teacher_topk_indices)
    s_lp_topk = F.log_softmax(s_logits_topk, dim=-1)
    # Forward-KL: Σ p_s · (log p_s − log p_t). См. предостережение в forward_kl_loss.
    loss = F.kl_div(input=t_lp_topk, target=s_lp_topk, log_target=True, reduction="none").sum(-1)
    loss = loss * (temperature ** 2)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.mean()


# ---------- Feature-level KD ----------

def feature_kd_loss(
    student_hiddens: Sequence[torch.Tensor],  # list of [B, T, H]
    teacher_hiddens: Sequence[torch.Tensor],  # list of [B, T, H], same shapes
    metric: Literal["mse", "cosine", "norm_mse"] = "norm_mse",
    layer_weights: Sequence[float] | None = None,
    reduction: Literal["mean", "sum"] = "mean",
) -> torch.Tensor:
    """Feature-level KD: расхождение между hidden states по выбранным слоям.

    metric:
      - 'mse': обычный mean squared error
      - 'cosine': 1 - cos_sim, инвариантен к норме
      - 'norm_mse': MSE после layer-norm каждого тензора (рекомендуется —
        компенсирует разные масштабы между слоями)

    layer_weights: опциональные веса для каждой точки supervision.
    """
    assert len(student_hiddens) == len(teacher_hiddens)
    n = len(student_hiddens)
    if layer_weights is None:
        layer_weights = [1.0 / n] * n
    assert len(layer_weights) == n

    losses = []
    for s, t, w in zip(student_hiddens, teacher_hiddens, layer_weights):
        assert s.shape == t.shape, f"shape mismatch: student {s.shape} vs teacher {t.shape}"
        # ВНИМАНИЕ: оставляем оригинальные dtype (обычно bf16) — иначе backward через
        # gradient-checkpointed модель ломается с "Found Float expected BFloat16".
        if metric == "mse":
            l = F.mse_loss(s, t, reduction="mean")
        elif metric == "cosine":
            s_flat = s.reshape(-1, s.shape[-1])
            t_flat = t.reshape(-1, t.shape[-1])
            l = (1.0 - F.cosine_similarity(s_flat, t_flat, dim=-1)).mean()
        elif metric == "norm_mse":
            # Нормализуем последнюю размерность (как LayerNorm без affine)
            s_n = F.layer_norm(s, (s.shape[-1],))
            t_n = F.layer_norm(t, (t.shape[-1],))
            l = F.mse_loss(s_n, t_n, reduction="mean")
        else:
            raise ValueError(f"unknown metric {metric}")
        losses.append(w * l)
    stacked = torch.stack(losses)
    return stacked.sum() if reduction == "sum" else stacked.mean() * n  # mean=сумма с весами; здесь mean даёт сумму weighted ≈ avg


# ---------- Combined KD-PV+ loss ----------

class KDPVLossConfig:
    """Конфигурация combined-loss для интеграции в PV-Tuning.

    Веса α, β, γ, δ — гиперпараметры sweep-а в Phase 1.
    """
    def __init__(
        self,
        forward_kl_weight: float = 1.0,   # α — baseline forward-KL (как в upstream)
        feature_kd_weight: float = 0.0,   # β — feature-level (NEW)
        reverse_kl_weight: float = 0.0,   # γ — reverse-KL (NEW)
        on_policy_weight: float = 0.0,    # δ — on-policy KD (NEW, см. scripts/on_policy.py)
        temperature: float = 1.0,
        feature_metric: Literal["mse", "cosine", "norm_mse"] = "norm_mse",
        feature_layers: Sequence[int] | None = None,  # индексы слоёв; None = [N/4, N/2, 3N/4, last]
    ):
        self.alpha = forward_kl_weight
        self.beta = feature_kd_weight
        self.gamma = reverse_kl_weight
        self.delta = on_policy_weight
        self.temperature = temperature
        self.feature_metric = feature_metric
        self.feature_layers = feature_layers

    def __repr__(self) -> str:
        return (f"KDPVLossConfig(α={self.alpha}, β={self.beta}, γ={self.gamma}, "
                f"δ={self.delta}, T={self.temperature}, "
                f"feature_metric={self.feature_metric}, feature_layers={self.feature_layers})")


def combined_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    student_hiddens: Sequence[torch.Tensor] | None,
    teacher_hiddens: Sequence[torch.Tensor] | None,
    config: KDPVLossConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Главная точка интеграции в PV-Tuning step.

    Возвращает: (total_loss, metrics_dict для логирования).
    """
    components: dict[str, torch.Tensor] = {}

    if config.alpha > 0:
        components["forward_kl"] = forward_kl_loss(
            student_logits, teacher_logits, config.temperature
        )
    if config.gamma > 0:
        components["reverse_kl"] = reverse_kl_loss(
            student_logits, teacher_logits, config.temperature
        )
    if config.beta > 0:
        assert student_hiddens is not None and teacher_hiddens is not None, \
            "feature-KD requested but hidden states not provided"
        components["feature_kd"] = feature_kd_loss(
            student_hiddens, teacher_hiddens, metric=config.feature_metric
        )
    # on-policy — отдельная точка вызова, тут не агрегируем

    weights = {"forward_kl": config.alpha, "reverse_kl": config.gamma, "feature_kd": config.beta}
    total = sum(weights[name] * comp for name, comp in components.items())
    metrics = {f"loss/{name}": comp.detach().item() for name, comp in components.items()}
    metrics["loss/total"] = total.detach().item()
    return total, metrics
