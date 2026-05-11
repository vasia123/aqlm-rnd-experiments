"""Phase 3 ResAQ: train low-rank residual UV^T поверх AQLM."""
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

from aqlm_rnd.decomp.res_aq import ResAQLinear, freeze_non_res_aq, wrap_quantized_with_res_aq
from aqlm_rnd.losses.cache import TeacherCache
from aqlm_rnd.losses.kd import forward_kl_loss, reverse_kl_loss


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--student", required=True)
    p.add_argument("--teacher-cache", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--init-scale", type=float, default=0.01)
    p.add_argument("--lr", type=float, default=1e-4)  # UV stronger needs larger lr
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--temperature", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] config: {vars(args)}")

    cache = TeacherCache(args.teacher_cache)
    model = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=args.device, low_cpu_mem_usage=True,
    )
    print(f"  loaded, VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")

    model, replaced = wrap_quantized_with_res_aq(
        model, rank=args.rank, init_scale=args.init_scale
    )
    print(f"  wrapped {len(replaced)} → ResAQLinear (rank={args.rank})")
    freeze_non_res_aq(model)
    model.train()
    model.config.use_cache = False
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"  trainable: {sum(p.numel() for p in trainable)/1e6:.1f}M, "
          f"VRAM {torch.cuda.memory_allocated()/1e9:.2f} GB")

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95))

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
        ids = cb.input_ids.to(args.device)
        out = model(ids, return_dict=True)
        t_logits = cb.logits.to(args.device, dtype=out.logits.dtype)
        loss = reverse_kl_loss(out.logits, t_logits, args.temperature)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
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

    # Сохранить только U/V (codebooks не меняются)
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, ResAQLinear):
            state[f"{name}.U"] = mod.U.detach().cpu()
            state[f"{name}.V"] = mod.V.detach().cpu()
    torch.save(state, out_path.with_suffix(".pt"))
    print(f"[{time.strftime('%H:%M:%S')}] saved → {out_path}")


if __name__ == "__main__":
    main()
