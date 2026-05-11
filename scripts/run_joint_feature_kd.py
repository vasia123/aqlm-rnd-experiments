"""Joint hybrid (codebooks + UV) + Feature-level KD (P1.1).

Расширение run_joint_kd_resaq.py:
  total_loss = reverse_kl_loss(logits) + β · feature_kd_loss(hidden_states)
где feature_kd_loss применяется на заданных layer indices.

Teacher cache должен иметь --save-hidden с указанными слоями.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from aqlm_rnd.decomp.res_aq import ResAQLinear
from aqlm_rnd.losses.cache import TeacherCache
from aqlm_rnd.losses.kd import reverse_kl_loss, feature_kd_loss
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
)
from run_joint_kd_resaq import wrap_trainable_with_res_aq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--teacher-cache", required=True, help="cache с hidden_states (см. --hidden-layers)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--init-scale", type=float, default=1e-3)
    ap.add_argument("--lr-codebooks", type=float, default=5e-6)
    ap.add_argument("--lr-uv", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--beta", type=float, default=0.5,
                    help="вес feature-loss относительно logit-KL")
    ap.add_argument("--feature-metric", default="norm_mse", choices=["norm_mse", "cosine"])
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] config: {vars(args)}", flush=True)

    cache = TeacherCache(args.teacher_cache)
    if not cache.has_hidden:
        raise RuntimeError(f"teacher cache {args.teacher_cache} не содержит hidden_states")
    # Узнаём какие слои сохранены
    sample_shard = cache._load_shard(0)
    if "hidden_layer_indices" not in sample_shard:
        raise RuntimeError("missing hidden_layer_indices in shard")
    hidden_layer_indices = sample_shard["hidden_layer_indices"].tolist()
    print(f"  cache hidden_layer_indices: {hidden_layer_indices}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map="cuda", low_cpu_mem_usage=True,
    )
    model, _ = convert_aqlm_model_to_trainable(model)
    # Оставляем gradient checkpointing включенным (auto-enabled в convert).
    # OOM без него на 8 GB Phi-3-mini с output_hidden_states=True.
    model, wrapped = wrap_trainable_with_res_aq(
        model, rank=args.rank, init_scale=args.init_scale,
    )
    print(f"  wrapped {len(wrapped)} → ResAQLinear(TrainableAQLinear)", flush=True)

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
    print(f"  trainable codebooks/scales: {sum(p.numel() for p in cb_params)/1e6:.1f}M", flush=True)
    print(f"  trainable U/V: {sum(p.numel() for p in uv_params)/1e6:.1f}M", flush=True)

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
        # output_hidden_states=True чтобы получить student hiddens
        out = model(ids, return_dict=True, output_hidden_states=True)
        t_logits = cb.logits.to("cuda", dtype=out.logits.dtype)

        kl_loss = reverse_kl_loss(out.logits, t_logits, args.temperature)
        # Приводим kl_loss к bf16 — иначе fp32 ↔ bf16 backward через checkpoint падает
        kl_loss = kl_loss.to(torch.bfloat16)

        # Feature KD по подмножеству layer'ов
        # out.hidden_states: tuple of (n_layers+1) tensors, каждый [B, T, H]
        # teacher hiddens: cb.hidden_states [num_layers_cached, B, T, H]
        # Используем bf16 для всех hidden states, иначе backward через checkpoint
        # ломается с "Found Float expected BFloat16".
        teacher_hs = cb.hidden_states.to("cuda", dtype=torch.bfloat16)  # [n_cached, B, T, H]
        feat_losses = []
        for cache_idx, layer_idx in enumerate(hidden_layer_indices):
            s_h = out.hidden_states[layer_idx]  # student, bf16
            t_h = teacher_hs[cache_idx]
            feat_losses.append(feature_kd_loss(s_h, t_h, metric=args.feature_metric))
        # feat_loss в bf16; приводим к dtype kl_loss для согласованного backward
        feat_loss = torch.stack(feat_losses).mean()

        loss = kl_loss + args.beta * feat_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(cb_params + uv_params, 1.0)
        opt.step()
        rec = {"step": step, "loss": loss.detach().item(),
               "kl": kl_loss.detach().item(),
               "feat": feat_loss.detach().item(),
               "t_s": time.time() - t_step,
               "vram_gb": torch.cuda.max_memory_allocated() / 1e9}
        metrics.append(rec)
        if step % 5 == 0 or step == args.steps - 1:
            print(f"  step {step:3d}: loss={rec['loss']:.4f} (kl={rec['kl']:.3f} "
                  f"feat={rec['feat']:.3f}) {rec['t_s']:.2f}s vram {rec['vram_gb']:.2f}GB",
                  flush=True)
        step += 1

    final = {"config": vars(args), "metrics": metrics,
             "hidden_layer_indices": hidden_layer_indices}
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
    print(f"[{time.strftime('%H:%M:%S')}] saved → {out_path}", flush=True)


if __name__ == "__main__":
    main()
