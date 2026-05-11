"""CLI для KD-PV+ fine-tuning.

Принимает свои `--kd-*` аргументы для конфигурации KD-loss, остальные
аргументы прокидывает в upstream `AQLM_upstream/finetune.py:main()`.

Примеры использования:

  # Pure forward-KL (новая опция, не как в upstream):
  python scripts/run_pv_kd.py \\
    --kd-forward-weight 1.0 --kd-reverse-weight 0.0 \\
    -- \\
    --base_model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \\
    --quantized_model_dir cache/quantized/tinyllama-1.1b-2bit-smoke \\
    ... (все upstream аргументы finetune.py после `--`)

  # Mixed KD + feature-KD на 4 точках:
  python scripts/run_pv_kd.py \\
    --kd-forward-weight 0.5 --kd-reverse-weight 0.5 \\
    --kd-feature-weight 0.1 --kd-feature-layers auto-4 \\
    --kd-teacher-cache cache/teacher/tinyllama \\
    -- \\
    ... upstream args ...

Сепаратор `--` обязателен: всё после него передаётся в upstream main().
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "AQLM_upstream"))


def parse_kd_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    """Парсит наши --kd-* аргументы до первого `--`."""
    if "--" in argv:
        sep = argv.index("--")
        own_argv = argv[:sep]
        upstream_argv = argv[sep + 1 :]
    else:
        own_argv = argv
        upstream_argv = []

    p = argparse.ArgumentParser(
        description="KD-PV+ wrapper. Use `--` to separate our args from upstream finetune.py args.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--kd-forward-weight", type=float, default=0.0,
                   help="α: вес forward-KL = KL(p_s||p_t), mean-seeking. Новизна Phase 1.")
    p.add_argument("--kd-reverse-weight", type=float, default=1.0,
                   help="γ: вес reverse-KL = KL(p_t||p_s), mode-seeking. По умолчанию 1.0 = baseline upstream.")
    p.add_argument("--kd-feature-weight", type=float, default=0.0,
                   help="β: вес feature-KD на per-layer hidden states.")
    p.add_argument("--kd-feature-layers", type=str, default=None,
                   help="Список индексов hidden states для feature-KD. "
                        "Спец-значения: 'auto-4' = равномерно 4 точки, 'auto-last' = только последний слой.")
    p.add_argument("--kd-feature-metric", choices=["mse", "cosine", "norm_mse"], default="norm_mse")
    p.add_argument("--kd-temperature", type=float, default=1.0)
    p.add_argument("--kd-teacher-cache", type=str, default=None,
                   help="Путь к teacher-cache (build_teacher_cache.py). Если задан — cache-mode (без on-the-fly teacher).")
    p.add_argument("--kd-metrics-out", type=str, default=None,
                   help="Куда сохранить JSON со списком loss-метрик каждого шага.")

    args = p.parse_args(own_argv)

    # Валидация: хотя бы один компонент > 0
    if args.kd_forward_weight + args.kd_reverse_weight + args.kd_feature_weight <= 0:
        p.error("хотя бы один из --kd-*-weight должен быть > 0")

    if args.kd_feature_weight > 0 and args.kd_feature_layers is None:
        p.error("--kd-feature-weight > 0 требует --kd-feature-layers")

    return args, upstream_argv


def _resolve_feature_layers(spec: str | None, n_total: int) -> list[int] | None:
    """Преобразовать 'auto-4' / 'auto-last' / '1,5,11,22' в список индексов."""
    if spec is None:
        return None
    if spec.startswith("auto-"):
        from aqlm_rnd.losses.cache import select_layers
        if spec == "auto-last":
            return [n_total - 1]
        k = int(spec.split("-")[1])
        return select_layers(n_total, points=k)
    return [int(x) for x in spec.split(",")]


def main():
    kd_args, upstream_argv = parse_kd_args(sys.argv[1:])

    from aqlm_rnd.losses.cache import TeacherCache
    from aqlm_rnd.losses.kd import KDPVLossConfig
    from aqlm_rnd.pv_patch.runner import install_kd_patch, get_metrics_log, reset_metrics_log

    # Загрузка teacher-cache если указан — заодно узнаём n_hidden_states для auto-layers
    cache = None
    n_total_layers = None
    if kd_args.kd_teacher_cache:
        cache = TeacherCache(kd_args.kd_teacher_cache)
        n_total_layers = cache.metadata.get("n_hidden_layers", 0) + 1  # +1 для embed
        print(f"[run_pv_kd] Loaded teacher cache: {cache.dir}, n_samples={len(cache)}, "
              f"n_hidden_states={n_total_layers}")

    feature_layers = _resolve_feature_layers(kd_args.kd_feature_layers, n_total_layers or 33)

    config = KDPVLossConfig(
        forward_kl_weight=kd_args.kd_forward_weight,
        reverse_kl_weight=kd_args.kd_reverse_weight,
        feature_kd_weight=kd_args.kd_feature_weight,
        temperature=kd_args.kd_temperature,
        feature_metric=kd_args.kd_feature_metric,
        feature_layers=feature_layers,
    )

    install_kd_patch(config, feature_layers=feature_layers, teacher_cache=cache)

    # Подменяем sys.argv и зовём upstream main
    saved_argv = sys.argv
    sys.argv = ["finetune.py"] + upstream_argv
    try:
        import finetune
        finetune.main()
    finally:
        sys.argv = saved_argv

        # Сохраняем metrics-log если запрошено
        if kd_args.kd_metrics_out:
            log = get_metrics_log()
            Path(kd_args.kd_metrics_out).parent.mkdir(parents=True, exist_ok=True)
            with open(kd_args.kd_metrics_out, "w") as f:
                json.dump(log, f, indent=2)
            print(f"[run_pv_kd] saved {len(log)} loss-records → {kd_args.kd_metrics_out}")


if __name__ == "__main__":
    main()
