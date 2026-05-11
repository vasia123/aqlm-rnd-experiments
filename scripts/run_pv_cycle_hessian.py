"""Full PV-cycle с Hessian-aware P-step (A100 80GB).

Поток:
  1. Загрузить FP teacher на GPU
  2. capture_input_hessians: forward calibration, накопить H per layer
  3. Загрузить student AQLM, конвертить в TrainableAQLinear (+ optional UV)
  4. Цикл { V-phase (KD AdamW), P-phase (Hessian reassign codes) }
  5. Save + eval

VRAM-budget (A100 80GB):
  FP teacher bf16: ~7 GB
  Hessians (128 × 3072² × 4) = 4.8 GB на CPU (или GPU)
  Student bf16: ~1.5 GB
  Cache loading: ~50 MB peak
  P-step buffers: ~5 GB peak (с row_chunk=4)
  AdamW state, activations: ~10 GB peak
Итого: ~25-30 GB. Запас огромный.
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
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from aqlm_rnd.decomp.res_aq import ResAQLinear
from aqlm_rnd.losses.cache import TeacherCache
from aqlm_rnd.losses.kd import reverse_kl_loss
from aqlm_rnd.quant.p_step_hessian import (
    capture_input_hessians,
    p_step_hessian_full_model,
)
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
)
from run_joint_kd_resaq import wrap_trainable_with_res_aq


@torch.no_grad()
def collect_target_module_names(student: nn.Module) -> list[str]:
    """Имена TrainableAQLinear/ResAQLinear для capture хешианов на teacher."""
    names = []
    for name, mod in student.named_modules():
        if isinstance(mod, TrainableAQLinear):
            names.append(name)
        elif isinstance(mod, ResAQLinear) and isinstance(mod.base, TrainableAQLinear):
            names.append(name)
    return names


def hybrid_target_adapter(name, wrapper, W_fp_gpu):
    """target = W_fp − UV для hybrid (AQ + low-rank residual)."""
    if isinstance(wrapper, ResAQLinear):
        uv = wrapper.U.float() @ wrapper.V.float()
        return W_fp_gpu - uv
    return W_fp_gpu


def run_v_phase(model, opt, cache, n_steps, temperature, seed, log_prefix=""):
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
        all_params = [p for g in opt.param_groups for p in g["params"]]
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
        metrics.append({
            "loss": loss.detach().item(),
            "t_s": time.time() - t_step,
            "vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        })
        if step % 10 == 0 or step == n_steps - 1:
            m = metrics[-1]
            print(f"{log_prefix}  V-step {step:3d}: loss={m['loss']:.4f} "
                  f"({m['t_s']:.2f}s, vram {m['vram_gb']:.2f}GB)", flush=True)
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--fp-teacher", required=True)
    ap.add_argument("--teacher-cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--use-uv", action="store_true")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--init-scale", type=float, default=1e-3)
    ap.add_argument("--lr-codebooks", type=float, default=5e-6)
    ap.add_argument("--lr-uv", type=float, default=5e-5)
    ap.add_argument("--temperature", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-cycles", type=int, default=3)
    ap.add_argument("--v-steps", type=int, default=50)
    ap.add_argument("--p-row-chunk", type=int, default=2,
                    help="row_chunk для Hessian P-step (на A100 80GB можно 2-4)")
    ap.add_argument("--p-step-first", action="store_true",
                    help="P-step до V-step (тёплый старт)")
    ap.add_argument("--hessian-cache", default=None,
                    help="путь для save/load капчуренных hessians (избежать повторного capture)")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] config: {vars(args)}", flush=True)

    cache = TeacherCache(args.teacher_cache)
    calib_ids = cache.input_ids  # [N, T]
    print(f"  calib: {tuple(calib_ids.shape)}", flush=True)

    # === step 1: load student ===
    print(f"[{time.strftime('%H:%M:%S')}] loading student {args.student}...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map="cuda", low_cpu_mem_usage=True,
    )
    model, _ = convert_aqlm_model_to_trainable(model)
    if args.use_uv:
        model, wrapped = wrap_trainable_with_res_aq(
            model, rank=args.rank, init_scale=args.init_scale,
        )
        print(f"  wrapped {len(wrapped)} → ResAQLinear", flush=True)
        target_adapter = hybrid_target_adapter
    else:
        target_adapter = None

    target_names = collect_target_module_names(model)
    print(f"  target modules: {len(target_names)}", flush=True)

    # === step 2: hessian capture or load ===
    hessians = None
    if args.hessian_cache and Path(args.hessian_cache).exists():
        print(f"[{time.strftime('%H:%M:%S')}] loading hessians from {args.hessian_cache}...", flush=True)
        hessians = torch.load(args.hessian_cache, map_location="cpu", weights_only=True)
        print(f"  loaded {len(hessians)} hessians", flush=True)

    if hessians is None:
        print(f"[{time.strftime('%H:%M:%S')}] loading FP teacher {args.fp_teacher} on GPU...", flush=True)
        fp_model = AutoModelForCausalLM.from_pretrained(
            args.fp_teacher, torch_dtype=torch.bfloat16, trust_remote_code=True,
            device_map="cuda", low_cpu_mem_usage=True,
        )
        fp_model.eval()
        print(f"  capturing input hessians ({len(target_names)} layers)...", flush=True)
        hessians = capture_input_hessians(
            fp_model, calib_ids, target_names, device="cuda", chunk_size=1,
        )
        if args.hessian_cache:
            Path(args.hessian_cache).parent.mkdir(parents=True, exist_ok=True)
            torch.save(hessians, args.hessian_cache)
            print(f"  saved hessians → {args.hessian_cache}", flush=True)

        # Освободить FP teacher на GPU (нужен будет позже как W_target source)
        # Для W_target используем встроенные .weight через тот же fp_model на GPU
        # — но student уже на GPU тоже. На A100 80GB можно держать оба.
        # Однако для P-step реализации мы используем FPTeacherLoader.get_weight,
        # которая ожидает CPU. Альтернатива: написать GPU-only вариант. Пока упростим:
        # сохраняем W_fp dict на CPU отдельно и удаляем fp_model.
        print(f"  extracting W_fp dict (на CPU)...", flush=True)
        # Используем уже существующий FPTeacherLoader-стиль: модули fp_model хранят .weight
        # Соберём словарь W_fp на CPU для каждого target_name.
        from aqlm_rnd.quant.fp_teacher import FPTeacherLoader  # noqa
        # Создадим shim класс
        class _GPUFPMirror:
            def __init__(self, model):
                self._modules_dict = {n: m for n, m in model.named_modules()}
            def has_weight(self, name):
                m = self._modules_dict.get(name)
                return isinstance(m, nn.Linear)
            def get_weight(self, name):
                # Возвращает CPU копию
                return self._modules_dict[name].weight.data.cpu()
        fp = _GPUFPMirror(fp_model)
        # Извлечём W_fp в dict сразу чтобы потом удалить fp_model
        W_fp_dict = {}
        for n in target_names:
            if fp.has_weight(n):
                W_fp_dict[n] = fp.get_weight(n).clone()  # CPU bf16
        del fp_model, fp
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  extracted {len(W_fp_dict)} W_fp tensors (CPU bf16)", flush=True)
    else:
        # Если хешианы из cache, нужно отдельно загрузить W_fp
        print(f"[{time.strftime('%H:%M:%S')}] loading FP teacher on CPU for W_fp...", flush=True)
        from aqlm_rnd.quant.fp_teacher import FPTeacherLoader
        fp_loader = FPTeacherLoader(args.fp_teacher, dtype=torch.bfloat16)
        W_fp_dict = {}
        for n in target_names:
            if fp_loader.has_weight(n):
                W_fp_dict[n] = fp_loader.get_weight(n).clone()
        fp_loader.close()
        del fp_loader
        gc.collect()

    # Создаём shim FP teacher для p_step функций
    class _DictFPTeacher:
        def __init__(self, W_dict):
            self._W = W_dict
        def has_weight(self, name): return name in self._W
        def get_weight(self, name): return self._W[name]
    fp_teacher = _DictFPTeacher(W_fp_dict)

    # === step 3: freeze non-target params ===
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
    print(f"  trainable cb/scales: {sum(p.numel() for p in cb_params)/1e6:.1f}M", flush=True)
    if uv_params:
        print(f"  trainable U/V: {sum(p.numel() for p in uv_params)/1e6:.1f}M", flush=True)

    groups = [{"params": cb_params, "lr": args.lr_codebooks}]
    if uv_params:
        groups.append({"params": uv_params, "lr": args.lr_uv})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    cycles_log = []
    if args.p_step_first:
        print(f"\n[{time.strftime('%H:%M:%S')}] === Initial Hessian P-step ===", flush=True)
        model.eval()
        p_stats = p_step_hessian_full_model(model, fp_teacher, hessians,
                                             target_adapter=target_adapter,
                                             row_chunk=args.p_row_chunk, verbose=True)
        avg_err_reduce = sum(s["err_reduce_frac"] for s in p_stats.values()) / max(1, len(p_stats))
        cycles_log.append({"phase": "P", "cycle": -1, "n_modules": len(p_stats),
                           "avg_err_reduce_frac": avg_err_reduce})
        model.train()
        torch.cuda.empty_cache()

    for cycle in range(args.n_cycles):
        print(f"\n[{time.strftime('%H:%M:%S')}] === Cycle {cycle}: V-phase ===", flush=True)
        model.train()
        v_metrics = run_v_phase(
            model, opt, cache, args.v_steps, args.temperature,
            seed=args.seed + cycle * args.v_steps,
            log_prefix=f"  c{cycle}"
        )
        cycles_log.append({"phase": "V", "cycle": cycle, "n_steps": args.v_steps,
                           "first_loss": v_metrics[0]["loss"],
                           "last_loss": v_metrics[-1]["loss"]})

        print(f"\n[{time.strftime('%H:%M:%S')}] === Cycle {cycle}: Hessian P-phase ===", flush=True)
        model.eval()
        p_stats = p_step_hessian_full_model(model, fp_teacher, hessians,
                                             target_adapter=target_adapter,
                                             row_chunk=args.p_row_chunk, verbose=True)
        avg_err_reduce = sum(s["err_reduce_frac"] for s in p_stats.values()) / max(1, len(p_stats))
        avg_changed = sum(s["changed_fraction"] for s in p_stats.values()) / max(1, len(p_stats))
        cycles_log.append({"phase": "P", "cycle": cycle, "n_modules": len(p_stats),
                           "avg_changed_fraction": avg_changed,
                           "avg_err_reduce_frac": avg_err_reduce})
        torch.cuda.empty_cache()

    # Save state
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
    print(f"\n[{time.strftime('%H:%M:%S')}] saved → {out_path}", flush=True)


if __name__ == "__main__":
    main()
