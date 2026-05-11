"""Full PV-Tuning cycle: V-step (KD, AdamW codebooks/scales) + P-step (k-means re-assignment).

Это **главный путь** к серьёзному улучшению на 8 ГБ:
  - V-step: уже работает (см. run_joint_kd_resaq.py)
  - P-step: новый, через CPU-offload FP teacher

Цикл:
  outer iterations:
    V-phase: K V-steps (KD loss)
    P-phase: реassign codes по всем модулям (target=W_fp или W_fp-UV)

Гипотеза: целевая планка авторов −0.71 PPL Wiki2 достижима только с P-step.
Наш V-only best: −0.022. Hybrid V+UV: −0.028. P-step должен дать существенно больше.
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
from aqlm_rnd.losses.cache import TeacherCache
from aqlm_rnd.losses.kd import reverse_kl_loss
from aqlm_rnd.quant.fp_teacher import FPTeacherLoader
from aqlm_rnd.quant.p_step import p_step_full_model, hybrid_target_adapter
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
)
from run_joint_kd_resaq import wrap_trainable_with_res_aq


def run_v_phase(model, opt, cache, n_steps, temperature, seed, log_prefix=""):
    """Запустить N V-steps (KD)."""
    metrics = []
    it = cache.iter_batches(1, shuffle=True, seed=seed)
    for step in range(n_steps):
        try:
            cb = next(it)
        except StopIteration:
            it = cache.iter_batches(1, shuffle=True, seed=seed + step + 1)
            cb = next(it)
        torch.cuda.reset_peak_memory_stats()
        t_step = time.time()
        ids = cb.input_ids.to("cuda")
        out = model(ids, return_dict=True)
        t_logits = cb.logits.to("cuda", dtype=out.logits.dtype)
        loss = reverse_kl_loss(out.logits, t_logits, temperature)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        # Get all params in opt
        all_params = [p for g in opt.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        metrics.append({"loss": loss.detach().item(),
                        "t_s": time.time() - t_step,
                        "vram_gb": torch.cuda.max_memory_allocated() / 1e9})
        if step % 10 == 0 or step == n_steps - 1:
            print(f"{log_prefix}  V-step {step:3d}: loss={metrics[-1]['loss']:.4f} "
                  f"({metrics[-1]['t_s']:.2f}s, vram {metrics[-1]['vram_gb']:.2f}GB)")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--fp-teacher", required=True)
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--use-uv", action="store_true", help="включить ResAQ UV-residual hybrid")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--init-scale", type=float, default=1e-3)
    ap.add_argument("--lr-codebooks", type=float, default=5e-6)
    ap.add_argument("--lr-uv", type=float, default=5e-5)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-cycles", type=int, default=3, help="число outer iterations (V+P)")
    ap.add_argument("--v-steps", type=int, default=50, help="V-steps per cycle")
    ap.add_argument("--p-row-chunk", type=int, default=4, help="row chunk для P-step")
    ap.add_argument("--p-step-first", action="store_true", help="P-step до первого V-step")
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

    if args.use_uv:
        model, wrapped = wrap_trainable_with_res_aq(model, rank=args.rank, init_scale=args.init_scale)
        print(f"  wrapped {len(wrapped)} → ResAQLinear(TrainableAQLinear)")
        target_adapter = hybrid_target_adapter
    else:
        target_adapter = None

    # Заморозить всё кроме codebooks/scales и (опционально) UV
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
    if uv_params:
        print(f"  trainable U/V: {sum(p.numel() for p in uv_params)/1e6:.1f}M")

    groups = [{"params": cb_params, "lr": args.lr_codebooks}]
    if uv_params:
        groups.append({"params": uv_params, "lr": args.lr_uv})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    # FP teacher на CPU — будет использован только в P-step фазах
    print(f"[{time.strftime('%H:%M:%S')}] loading FP teacher on CPU...")
    fp = FPTeacherLoader(args.fp_teacher, dtype=torch.bfloat16)

    cycles_log = []

    if args.p_step_first:
        print(f"\n[{time.strftime('%H:%M:%S')}] === Initial P-step (before any V) ===")
        model.eval()
        p_stats = p_step_full_model(model, fp, target_adapter=target_adapter,
                                     row_chunk=args.p_row_chunk, verbose=True)
        cycles_log.append({"phase": "P", "cycle": -1, "modules_processed": len(p_stats)})
        model.train()
        torch.cuda.empty_cache()

    for cycle in range(args.n_cycles):
        print(f"\n[{time.strftime('%H:%M:%S')}] === Cycle {cycle}: V-phase ({args.v_steps} steps) ===")
        model.train()
        v_metrics = run_v_phase(
            model, opt, cache, args.v_steps, args.temperature,
            seed=args.seed + cycle * args.v_steps,
            log_prefix=f"  c{cycle}"
        )
        cycles_log.append({"phase": "V", "cycle": cycle, "n_steps": args.v_steps,
                           "first_loss": v_metrics[0]["loss"],
                           "last_loss": v_metrics[-1]["loss"]})

        print(f"\n[{time.strftime('%H:%M:%S')}] === Cycle {cycle}: P-phase ===")
        model.eval()  # detach grads for P-step
        p_stats = p_step_full_model(model, fp, target_adapter=target_adapter,
                                     row_chunk=args.p_row_chunk, verbose=True)
        # aggregate metrics
        avg_changed = sum(s["changed_fraction"] for s in p_stats.values()) / max(1, len(p_stats))
        cycles_log.append({"phase": "P", "cycle": cycle, "n_modules": len(p_stats),
                           "avg_changed_fraction": avg_changed})
        torch.cuda.empty_cache()

    # Освободить FP teacher
    fp.close()
    del fp
    gc.collect()

    # Сохранение
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, TrainableAQLinear):
            state[f"{name}.codebooks"] = mod.codebooks.detach().cpu()
            state[f"{name}.scales"] = mod.scales.detach().cpu()
            state[f"{name}.codes"] = mod.codes.detach().cpu().to(torch.int32)
        elif isinstance(mod, ResAQLinear):
            state[f"{name}.base.codebooks"] = mod.base.codebooks.detach().cpu()
            state[f"{name}.base.scales"] = mod.base.scales.detach().cpu()
            state[f"{name}.base.codes"] = mod.base.codes.detach().cpu().to(torch.int32)
            state[f"{name}.U"] = mod.U.detach().cpu()
            state[f"{name}.V"] = mod.V.detach().cpu()
    torch.save(state, out_path.with_suffix(".pt"))

    final = {"config": vars(args), "cycles": cycles_log}
    with open(out_path, "w") as f:
        json.dump(final, f, indent=2)
    print(f"\n[{time.strftime('%H:%M:%S')}] saved → {out_path}")


if __name__ == "__main__":
    main()
