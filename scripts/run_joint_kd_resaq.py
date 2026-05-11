"""Joint training: codebooks + UV residual + reverse-KL.

Hybrid Phase 1 + Phase 3: одновременно V-tune codebooks (наш best) И UV-residual.
Гипотеза: суммарный эффект > Phase 1 alone (-0.022) и > Phase 3 alone (-0.001).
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
import torch.nn as nn
from transformers import AutoModelForCausalLM

from aqlm_rnd.decomp.res_aq import ResAQLinear
from aqlm_rnd.losses.cache import TeacherCache
from aqlm_rnd.losses.kd import reverse_kl_loss
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
)


def wrap_trainable_with_res_aq(model: nn.Module, rank: int = 16, init_scale: float = 1e-3):
    """Замена TrainableAQLinear на ResAQLinear(base=TrainableAQLinear)."""
    wrapped = []
    to_wrap = []
    for parent_name, parent in model.named_modules():
        for attr_name, child in list(parent.named_children()):
            if isinstance(child, TrainableAQLinear):
                full = f"{parent_name}.{attr_name}" if parent_name else attr_name
                to_wrap.append((parent, attr_name, child))
                wrapped.append(full)
    device = next(model.parameters()).device
    for parent, attr_name, tlin in to_wrap:
        new_mod = ResAQLinear(
            base=tlin, in_features=tlin.in_features, out_features=tlin.out_features,
            rank=rank, init_scale=init_scale, device=device, dtype=torch.bfloat16,
        )
        # ОЧЕНЬ ВАЖНО: TrainableAQLinear-base должен иметь grad на codebooks/scales
        new_mod.base.codebooks.requires_grad_(True)
        new_mod.base.scales.requires_grad_(True)
        setattr(parent, attr_name, new_mod)
    return model, wrapped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--init-scale", type=float, default=1e-3)
    ap.add_argument("--lr-codebooks", type=float, default=5e-6)
    ap.add_argument("--lr-uv", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] config: {vars(args)}")

    cache = TeacherCache(args.teacher_cache)
    model = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map="cuda", low_cpu_mem_usage=True,
    )
    model, _ = convert_aqlm_model_to_trainable(model)
    model, wrapped = wrap_trainable_with_res_aq(
        model, rank=args.rank, init_scale=args.init_scale,
    )
    print(f"  wrapped {len(wrapped)} → ResAQLinear(TrainableAQLinear)")

    # Заморозить всё кроме codebooks/scales и UV
    for module in model.modules():
        if not isinstance(module, (TrainableAQLinear, ResAQLinear)):
            for p in module.parameters(recurse=False):
                p.requires_grad_(False)

    model.train()
    model.config.use_cache = False

    # Separate parameter groups для lr scheduling
    cb_params, uv_params = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if "codebooks" in name or "scales" in name:
                cb_params.append(p)
            elif name.endswith(".U") or name.endswith(".V"):
                uv_params.append(p)
    print(f"  trainable codebooks/scales: {sum(p.numel() for p in cb_params)/1e6:.1f}M")
    print(f"  trainable U/V: {sum(p.numel() for p in uv_params)/1e6:.1f}M")
    print(f"  VRAM: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    opt = torch.optim.AdamW([
        {"params": cb_params, "lr": args.lr_codebooks},
        {"params": uv_params, "lr": args.lr_uv},
    ], betas=(0.9, 0.95))

    metrics = []
    it = cache.iter_batches(1, shuffle=True, seed=args.seed)
    step = 0
    while step < args.steps:
        try:
            cb = next(it)
        except StopIteration:
            it = cache.iter_batches(1, shuffle=True, seed=args.seed + step)
            cb = next(it)
        torch.cuda.reset_peak_memory_stats()
        t_step = time.time()
        ids = cb.input_ids.to("cuda")
        out = model(ids, return_dict=True)
        t_logits = cb.logits.to("cuda", dtype=out.logits.dtype)
        loss = reverse_kl_loss(out.logits, t_logits, args.temperature)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cb_params + uv_params, 1.0)
        opt.step()
        rec = {"step": step, "loss": loss.detach().item(),
               "t_s": time.time() - t_step,
               "vram_gb": torch.cuda.max_memory_allocated() / 1e9}
        metrics.append(rec)
        if step % 5 == 0 or step == args.steps - 1:
            print(f"  step {step:3d}: loss={rec['loss']:.4f} "
                  f"({rec['t_s']:.2f}s, vram {rec['vram_gb']:.2f}GB)")
        step += 1

    final = {"config": vars(args), "metrics": metrics}
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2)

    # Сохранить и codebooks/scales и U/V
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, ResAQLinear):
            state[f"{name}.base.codebooks"] = mod.base.codebooks.detach().cpu()
            state[f"{name}.base.scales"] = mod.base.scales.detach().cpu()
            state[f"{name}.U"] = mod.U.detach().cpu()
            state[f"{name}.V"] = mod.V.detach().cpu()
    torch.save(state, out_path.with_suffix(".pt"))
    print(f"[{time.strftime('%H:%M:%S')}] saved → {out_path}")


if __name__ == "__main__":
    main()
