"""Variant B: Hadamard wrapping + KD-V-tune.

Цель: проверить может ли V-tuning compensate за rotation-induced distortion.
Reverse-KL T=2 lr=5e-6 50 steps — our Phase 1 best config.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import AutoModelForCausalLM

from aqlm_rnd.losses.cache import TeacherCache
from aqlm_rnd.losses.kd import KDPVLossConfig, forward_kl_loss, reverse_kl_loss
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
    freeze_non_aqlm,
)
from aqlm_rnd.rotation.wrapper import wrap_all_quantized_linear


def kd_loss_step(s_logits, cache_batch, config):
    """Reverse-KL T=2 from full logits cache."""
    t_logits = cache_batch.logits.to(s_logits.device, dtype=s_logits.dtype)
    components = {}
    if config.alpha > 0:
        components["forward_kl"] = forward_kl_loss(s_logits, t_logits, config.temperature)
    if config.gamma > 0:
        components["reverse_kl"] = reverse_kl_loss(s_logits, t_logits, config.temperature)
    weights = {"forward_kl": config.alpha, "reverse_kl": config.gamma}
    total = sum(weights[k] * v for k, v in components.items())
    metrics = {f"loss/{k}": v.detach().item() for k, v in components.items()}
    metrics["loss/total"] = total.detach().item()
    return total, metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--rotation-seed", type=int, default=42)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[{time.strftime('%H:%M:%S')}] config: {vars(args)}")

    cache = TeacherCache(args.teacher_cache)
    print(f"  cache: n={len(cache)}, has_full_logits={cache.topk_logits == 0}")

    # Load
    model = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=args.device, low_cpu_mem_usage=True,
    )
    print(f"  loaded, VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # КЛЮЧЕВОЙ ШАГ: сначала convert to trainable, потом wrap
    # convert меняет QuantizedLinear → TrainableAQLinear (с gradient)
    # wrap оборачивает TrainableAQLinear → HadamardWrapper(TrainableAQLinear)
    model, replaced = convert_aqlm_model_to_trainable(model)
    print(f"  converted {len(replaced)} QuantizedLinear → TrainableAQLinear")
    model, wrapped = wrap_all_quantized_linear(
        model, seed_base=args.rotation_seed, target_class_name="TrainableAQLinear",
    )
    print(f"  wrapped {len(wrapped)} TrainableAQLinear in Hadamard rotation")

    # Заморозить всё кроме codebooks/scales
    freeze_non_aqlm(model)
    model.train()
    model.config.use_cache = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"  trainable params: {sum(p.numel() for p in trainable_params)/1e6:.1f}M")
    print(f"  VRAM after setup: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    config = KDPVLossConfig(
        forward_kl_weight=0.0, reverse_kl_weight=1.0,
        temperature=args.temperature,
    )
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95))

    metrics_history = []
    cache_iter = cache.iter_batches(1, shuffle=True, seed=args.seed)
    step = 0
    while step < args.steps:
        try:
            cache_batch = next(cache_iter)
        except StopIteration:
            cache_iter = cache.iter_batches(1, shuffle=True, seed=args.seed + step)
            cache_batch = next(cache_iter)

        torch.cuda.reset_peak_memory_stats()
        t_step = time.time()
        ids = cache_batch.input_ids.to(args.device)
        out = model(ids, return_dict=True)
        loss, m = kd_loss_step(out.logits, cache_batch, config)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        opt.step()
        m["step"] = step
        m["step_time_s"] = time.time() - t_step
        m["peak_vram_gb"] = torch.cuda.max_memory_allocated() / 1e9
        metrics_history.append(m)
        if step % 5 == 0 or step == args.steps - 1:
            print(f"  step {step:3d}: loss={m['loss/total']:.4f} "
                  f"({m['step_time_s']:.2f}s, vram {m['peak_vram_gb']:.2f}GB)")
        step += 1

    final = {"config": vars(args), "metrics": metrics_history}
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2)
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, TrainableAQLinear):
            # The path может содержать ".base." из HadamardWrapper.base
            state[f"{name}.codebooks"] = mod.codebooks.detach().cpu()
            state[f"{name}.scales"] = mod.scales.detach().cpu()
    torch.save(state, out_path.with_suffix(".pt"))
    print(f"[{time.strftime('%H:%M:%S')}] saved → {out_path}")


if __name__ == "__main__":
    main()
