"""KD-V-tuning поверх AQLM модели (Phase 1).

Упрощённый вариант PV-Tuning без P-step: тренируем только continuous
codebooks/scales (V-step), используя различные KD-loss-ы.

Архитектура:
  1. Загрузить AQLM-квантованную модель (HF inference format)
  2. Конвертировать QuantizedLinear → TrainableAQLinear (differentiable)
  3. Заморозить всё кроме codebooks/scales
  4. Train: KD-loss (forward/reverse/mixed/top-k) против teacher-cache
  5. Восстановить модель в inference-формате и eval

Использование:

  python scripts/run_kd_v_tune.py \\
    --student ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16 \\
    --teacher-cache cache/teacher/phi3_mini_fp \\
    --kd-forward-weight 0.5 --kd-reverse-weight 0.5 \\
    --temperature 1.0 \\
    --steps 100 --batch-size 1 --lr 1e-4 \\
    --out results/kd_v_tune/forward05_reverse05.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from aqlm_rnd.losses.cache import TeacherCache
from aqlm_rnd.losses.kd import (
    KDPVLossConfig,
    forward_kl_loss,
    reverse_kl_loss,
    topk_kl_loss,
)
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
    freeze_non_aqlm,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--student", required=True, help="HF id квантованной AQLM модели")
    p.add_argument("--teacher-cache", required=True, help="директория с teacher cache")
    p.add_argument("--out", required=True, help="JSON output: метрики + конфиг")

    p.add_argument("--kd-forward-weight", type=float, default=0.5)
    p.add_argument("--kd-reverse-weight", type=float, default=0.5)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--use-topk-kl", action="store_true",
                   help="использовать top-k truncated KL (требует topk_logits в cache)")

    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-every", type=int, default=10)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def kd_loss_step(
    student_logits: torch.Tensor,
    cache_batch,
    config: KDPVLossConfig,
    use_topk: bool,
) -> tuple[torch.Tensor, dict]:
    """Compute combined KD loss from teacher cache."""
    components = {}

    if use_topk:
        assert cache_batch.topk_values is not None
        topk_v = cache_batch.topk_values.to(student_logits.device, dtype=student_logits.dtype)
        topk_i = cache_batch.topk_indices.to(student_logits.device).long()
        if config.alpha > 0:
            components["forward_kl"] = topk_kl_loss(
                student_logits, topk_v, topk_i, config.temperature
            )
        if config.gamma > 0:
            raise ValueError("reverse-KL в top-k режиме некорректен (см. pv_patch/loss.py)")
    else:
        assert cache_batch.logits is not None
        t_logits = cache_batch.logits.to(student_logits.device, dtype=student_logits.dtype)
        if config.alpha > 0:
            components["forward_kl"] = forward_kl_loss(student_logits, t_logits, config.temperature)
        if config.gamma > 0:
            components["reverse_kl"] = reverse_kl_loss(student_logits, t_logits, config.temperature)

    weights = {"forward_kl": config.alpha, "reverse_kl": config.gamma}
    total = sum(weights[name] * comp for name, comp in components.items())
    metrics = {f"loss/{k}": v.detach().item() for k, v in components.items()}
    metrics["loss/total"] = total.detach().item()
    return total, metrics


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    log_path = out_path.with_suffix(".log")
    print(f"[{time.strftime('%H:%M:%S')}] config: {vars(args)}")

    # ---------- Teacher cache ----------
    print(f"[{time.strftime('%H:%M:%S')}] loading teacher cache from {args.teacher_cache}")
    cache = TeacherCache(args.teacher_cache)
    print(f"  cache: n_samples={len(cache)}, seqlen={cache.seqlen}, topk_logits={cache.topk_logits}, has_hidden={cache.has_hidden}")

    # ---------- Student model ----------
    print(f"[{time.strftime('%H:%M:%S')}] loading student: {args.student}")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        args.student,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map=args.device,
        low_cpu_mem_usage=True,
    )
    print(f"  loaded in {time.time()-t0:.1f}s, VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")

    print(f"[{time.strftime('%H:%M:%S')}] converting QuantizedLinear → TrainableAQLinear")
    model, replaced = convert_aqlm_model_to_trainable(model)
    freeze_non_aqlm(model)
    model.train()
    model.config.use_cache = False
    print(f"  replaced {len(replaced)} modules, VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"  trainable params: {n_trainable/1e6:.1f}M")

    # ---------- Optimizer ----------
    config = KDPVLossConfig(
        forward_kl_weight=args.kd_forward_weight,
        reverse_kl_weight=args.kd_reverse_weight,
        temperature=args.temperature,
    )
    optimizer = torch.optim.AdamW(
        trainable_params, lr=args.lr, weight_decay=args.weight_decay,
        betas=(0.9, 0.95), eps=1e-8,
    )

    # ---------- Training loop ----------
    print(f"[{time.strftime('%H:%M:%S')}] starting train: {config}, steps={args.steps}")
    metrics_history = []
    cache_iter = cache.iter_batches(args.batch_size, shuffle=True, seed=args.seed)
    step = 0
    while step < args.steps:
        try:
            cache_batch = next(cache_iter)
        except StopIteration:
            cache_iter = cache.iter_batches(args.batch_size, shuffle=True, seed=args.seed + step)
            cache_batch = next(cache_iter)

        input_ids = cache_batch.input_ids.to(args.device)
        torch.cuda.reset_peak_memory_stats()
        t_step = time.time()

        out = model(input_ids, return_dict=True)
        loss, metrics = kd_loss_step(out.logits, cache_batch, config, args.use_topk_kl)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
        optimizer.step()

        step_time = time.time() - t_step
        peak_vram = torch.cuda.max_memory_allocated() / 1e9
        metrics.update({"step": step, "step_time_s": step_time, "peak_vram_gb": peak_vram})
        metrics_history.append(metrics)

        if step % args.log_every == 0 or step == args.steps - 1:
            print(f"  step {step:4d}: loss={metrics['loss/total']:.4f} "
                  f"({step_time:.2f}s, vram {peak_vram:.2f}GB)")
        step += 1

    # ---------- Save results ----------
    final = {
        "config": vars(args),
        "kd_config": {"alpha": config.alpha, "gamma": config.gamma, "T": config.temperature},
        "metrics": metrics_history,
        "final_loss": metrics_history[-1]["loss/total"] if metrics_history else None,
    }
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2)
    print(f"[{time.strftime('%H:%M:%S')}] saved → {out_path}")

    # Save trained codebooks/scales for later eval — отдельная сейв-точка
    state_path = out_path.with_suffix(".pt")
    trained_state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, TrainableAQLinear):
            trained_state[f"{name}.codebooks"] = mod.codebooks.detach().cpu()
            trained_state[f"{name}.scales"] = mod.scales.detach().cpu()
    torch.save(trained_state, state_path)
    print(f"  saved trained codebooks → {state_path} ({len(trained_state)//2} modules)")


if __name__ == "__main__":
    main()
