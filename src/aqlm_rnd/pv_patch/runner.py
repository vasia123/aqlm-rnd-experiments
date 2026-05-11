"""Monkey-patch upstream finetune.compute_loss_on_batch для KD-PV+.

Использование (см. scripts/run_pv_kd.py):
    1. Парсим свои `--kd-*` аргументы → KDPVLossConfig.
    2. `install_kd_patch(config, feature_layers, teacher_cache)`.
    3. Передаём оставшиеся sys.argv в `finetune.main()`.

Логика adapter-функции:
  - совместима с сигнатурой upstream: (batch, teacher_model, student_model, *, amp_dtype, max_tokens_per_chunk)
  - игнорирует max_tokens_per_chunk (наши тесты на маленьких моделях, без chunking)
  - не игнорирует amp_dtype: используем autocast как в upstream
  - использует teacher_signals из cache если установлен, иначе вызывает teacher_model
"""
from __future__ import annotations

from typing import Sequence

import torch

from aqlm_rnd.losses.cache import TeacherBatch, TeacherCache
from aqlm_rnd.losses.kd import KDPVLossConfig
from aqlm_rnd.pv_patch.loss import compute_kd_loss_on_batch


# Глобальный state — устанавливается перед запуском, читается из patched-функции
_GLOBAL: dict = {
    "config": None,
    "feature_layers": None,
    "teacher_cache": None,
    "metrics_log": [],  # list of dict — для последующей агрегации
}


def set_kd_config(
    config: KDPVLossConfig,
    feature_layers: Sequence[int] | None = None,
    teacher_cache: TeacherCache | None = None,
) -> None:
    """Установить KD-PV+ глобальный config (без модификации upstream)."""
    _GLOBAL["config"] = config
    _GLOBAL["feature_layers"] = list(feature_layers) if feature_layers else None
    _GLOBAL["teacher_cache"] = teacher_cache
    _GLOBAL["metrics_log"] = []


def install_kd_patch(
    config: KDPVLossConfig,
    feature_layers: Sequence[int] | None = None,
    teacher_cache: TeacherCache | None = None,
) -> None:
    """Установить KD-PV+ глобальный config И подменить upstream finetune.compute_loss_on_batch.

    Должно быть вызвано ДО `finetune.main()`.
    """
    set_kd_config(config, feature_layers, teacher_cache)

    import finetune  # AQLM upstream module — должен быть импортируем (PYTHONPATH)
    finetune.compute_loss_on_batch = _patched_compute_loss_on_batch
    print(f"[KD-PV+ patch] installed: {config}")
    if feature_layers:
        print(f"[KD-PV+ patch] feature_layers={feature_layers}")
    if teacher_cache is not None:
        print(f"[KD-PV+ patch] teacher_cache mode enabled, n_samples={len(teacher_cache)}")


def _patched_compute_loss_on_batch(
    batch,
    teacher_model,
    student_model,
    *,
    amp_dtype,
    max_tokens_per_chunk,
) -> torch.Tensor:
    """Drop-in замена `finetune.compute_loss_on_batch`.

    Контракт: сигнатура совпадает с upstream, возвращается скаляр-loss.
    Не использует max_tokens_per_chunk (наш текущий sweep — маленькие модели).
    """
    config: KDPVLossConfig = _GLOBAL["config"]
    feature_layers = _GLOBAL["feature_layers"]
    cache: TeacherCache | None = _GLOBAL["teacher_cache"]
    assert config is not None, "install_kd_patch() не вызван"

    teacher_signals: TeacherBatch | None = None
    if cache is not None:
        # batch — обычно dict с input_ids. Берём индексы из батча, если они проброшены.
        # Ловушка: upstream finetune.py не использует indices напрямую — он семплирует
        # input_ids из torch dataset. В этом случае cache-mode требует синхронизации.
        # На данный момент: cache-mode поддерживается только если в батче есть 'cache_indices'.
        cache_indices = batch.get("cache_indices") if isinstance(batch, dict) else None
        if cache_indices is not None:
            teacher_signals = cache.get_batch(cache_indices.tolist())

    with torch.amp.autocast("cuda", enabled=amp_dtype is not None, dtype=amp_dtype):
        loss, metrics = compute_kd_loss_on_batch(
            batch,
            student_model,
            teacher_signals=teacher_signals,
            teacher_model=teacher_model if teacher_signals is None else None,
            config=config,
            feature_layers=feature_layers,
        )
    _GLOBAL["metrics_log"].append(metrics)
    return loss


def get_metrics_log() -> list[dict]:
    """Доступ к собранным metrics после finetune.main() — для записи в JSON."""
    return _GLOBAL["metrics_log"]


def reset_metrics_log() -> None:
    _GLOBAL["metrics_log"] = []
