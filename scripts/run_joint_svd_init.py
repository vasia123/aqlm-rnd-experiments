"""Joint training с SVD-init UV (P2.1).

Отличие от run_joint_kd_resaq.py:
  Перед train: загружаем FP teacher на CPU, для каждого ResAQLinear считаем
  top-r SVD от (W_fp - W_aqlm), инициализируем U и V результатом.
  После: освобождаем FP teacher и обычный train loop.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from transformers import AutoModelForCausalLM

from aqlm_rnd.decomp.res_aq import ResAQLinear
from aqlm_rnd.decomp.svd_init import svd_init_uv
from aqlm_rnd.losses.cache import TeacherCache
from aqlm_rnd.losses.kd import reverse_kl_loss
from aqlm_rnd.quant.fp_teacher import FPTeacherLoader
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
)
from run_joint_kd_resaq import wrap_trainable_with_res_aq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--fp-teacher", required=True, help="HF id для FP teacher (на CPU)")
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--init-scale", type=float, default=1e-3, help="используется только если --no-svd-init")
    ap.add_argument("--no-svd-init", action="store_true")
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

    svd_stats = None
    if not args.no_svd_init:
        print(f"[{time.strftime('%H:%M:%S')}] loading FP teacher on CPU...")
        fp = FPTeacherLoader(args.fp_teacher, dtype=torch.bfloat16)
        print(f"[{time.strftime('%H:%M:%S')}] running SVD-init...")
        svd_stats = svd_init_uv(model, fp, device="cuda", verbose=True)
        # Освободить FP teacher
        fp.close()
        del fp
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[{time.strftime('%H:%M:%S')}] VRAM after FP release: {torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Заморозить всё кроме codebooks/scales и UV
    for module in model.modules():
        if not isinstance(module, (TrainableAQLinear, ResAQLinear)):
            for p in module.parameters(recurse=False):
                p.requires_grad_(False)

    model.train()
    model.config.use_cache = False

    cb_params, uv_params = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            if "codebooks" in name or "scales" in name:
                cb_params.append(p)
            elif name.endswith(".U") or name.endswith(".V"):
                uv_params.append(p)
    print(f"  trainable codebooks/scales: {sum(p.numel() for p in cb_params)/1e6:.1f}M")
    print(f"  trainable U/V: {sum(p.numel() for p in uv_params)/1e6:.1f}M")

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

    final = {"config": vars(args), "metrics": metrics, "svd_init_stats_count": len(svd_stats) if svd_stats else 0}
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2)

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
