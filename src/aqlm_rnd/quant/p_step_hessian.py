"""Hessian-aware P-step (PV-Tuning style).

Минимизирует layer-wise reconstruction loss:
  ‖f_layer_quant(X) − f_layer_fp(X)‖²  ≡  ‖X (W − W_q)^T‖²

В отличие от Frobenius P-step (`p_step.py`), правильно учитывает распределение
активаций X через layer-input Hessian H = X^T X / N.

Score для каждого (row i, group j, code k):
  residual_ij_k = W_fp[i, j·g:(j+1)·g] − scale[i] · cb[k]
  score_ij_k = residual_ij_k @ H_j @ residual_ij_k^T

Где H_j = H[j·g:(j+1)·g, j·g:(j+1)·g] — block Hessian для группы j.

Pipeline:
  1. capture_input_hessians(fp_teacher, calib_data) → {layer_name: H [in, in]}
  2. reassign_codes_hessian(student_module, W_target, H_groups) — per-module
"""
from __future__ import annotations

import gc
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


@torch.no_grad()
def capture_input_hessians(
    teacher_model: nn.Module,
    calib_input_ids: torch.Tensor,
    target_module_names: list[str],
    device: str = "cuda",
    chunk_size: int = 1,
    verbose: bool = True,
) -> dict[str, torch.Tensor]:
    """Прогон calibration через teacher и накопление H = X^T X для каждого target layer.

    Args:
      teacher_model: FP teacher (на GPU)
      calib_input_ids: [N, T] токены
      target_module_names: список названий nn.Linear из teacher (совпадают с student)
      chunk_size: batch sequences (контроль VRAM)

    Returns: {name: H [in_features, in_features] fp32 on CPU}
    """
    name_to_module = {n: m for n, m in teacher_model.named_modules() if n in set(target_module_names)}
    missing = set(target_module_names) - set(name_to_module.keys())
    if missing:
        raise RuntimeError(f"Не нашли {len(missing)} модулей в teacher: {list(missing)[:5]}...")

    # Аккумуляторы H (fp32 на GPU; перенесём на CPU в конце)
    hessians: dict[str, torch.Tensor] = {}
    token_counts: dict[str, int] = {}
    handles = []

    def make_hook(name):
        def hook(module, args, kwargs=None):
            x = args[0]  # [B, T, in_features]
            x = x.detach().to(torch.float32)
            # X^T X по последней размерности
            x_flat = x.reshape(-1, x.shape[-1])  # [B·T, in]
            xtx = x_flat.T @ x_flat  # [in, in]
            if name not in hessians:
                hessians[name] = xtx
                token_counts[name] = x_flat.shape[0]
            else:
                hessians[name] += xtx
                token_counts[name] += x_flat.shape[0]
        return hook

    for name, mod in name_to_module.items():
        h = mod.register_forward_pre_hook(make_hook(name))
        handles.append(h)

    teacher_model.eval()
    n = calib_input_ids.shape[0]
    t0 = time.time()
    try:
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            batch = calib_input_ids[start:end].to(device)
            _ = teacher_model(batch, return_dict=True)
            if verbose and (start // chunk_size) % 10 == 0:
                print(f"  hessian capture: batch {start}-{end}/{n} "
                      f"(vram {torch.cuda.memory_allocated()/1e9:.2f}GB, "
                      f"{time.time()-t0:.1f}s)", flush=True)
    finally:
        for h in handles:
            h.remove()

    # Перенос на CPU + нормализация на число токенов
    out = {}
    for name, H_sum in hessians.items():
        N = token_counts[name]
        H_mean = (H_sum / N).cpu()
        out[name] = H_mean
    if verbose:
        print(f"  hessian capture: {len(out)} layers, {time.time()-t0:.1f}s", flush=True)
    return out


@torch.no_grad()
def reassign_codes_hessian(
    module,  # TrainableAQLinear
    W_target: torch.Tensor,
    H: torch.Tensor,
    row_chunk: int = 2,
    compute_dtype: torch.dtype = torch.float32,
    verbose: bool = False,
) -> dict:
    """Hessian-aware P-step для одного TrainableAQLinear.

    Args:
      module: TrainableAQLinear (num_codebooks=1)
      W_target: [out, in], on GPU
      H: [in, in], Hessian = X^T X / N, fp32 on GPU
      row_chunk: размер batch по out_features
    """
    from aqlm_rnd.quant.trainable_linear import TrainableAQLinear  # avoid circular
    if module.num_codebooks != 1:
        raise NotImplementedError("Hessian P-step: только num_codebooks=1")
    device = module.codebooks.device
    out_f, in_f = module.out_features, module.in_features
    g = module.in_group_size
    n_groups = module.n_groups
    K = module.codebook_size

    W_target = W_target.to(device=device, dtype=compute_dtype, copy=False)
    W_tgt_g = W_target.view(out_f, n_groups, g)  # [out, n_groups, g]
    H = H.to(device=device, dtype=compute_dtype, copy=False)
    # Получить block-diagonal H по группам: [n_groups, g, g]
    H_groups = torch.empty((n_groups, g, g), device=device, dtype=compute_dtype)
    for j in range(n_groups):
        H_groups[j] = H[j*g:(j+1)*g, j*g:(j+1)*g]

    cb = module.codebooks.squeeze(0).squeeze(1).to(compute_dtype)  # [K, g]
    scale = module.scales.view(out_f).to(compute_dtype)
    old_codes = module.codes.squeeze(-1).clone()  # [out, n_groups]
    new_codes = torch.empty_like(old_codes, dtype=torch.int32)

    # Hessian-weighted frobenius для метрики "до/после"
    W_dq_before = module.dequantize_weight().to(compute_dtype)
    diff_b = W_dq_before - W_target
    # ‖X (W_q - W_t)^T‖² = trace((W_q - W_t) H (W_q - W_t)^T) — per row sum
    # diff_b: [out, in]; (diff_b @ H) * diff_b → [out, in]
    err_b = (diff_b @ H * diff_b).sum().item()

    t0 = time.time()
    # Оптимизация: разложить ‖r‖²_H = ‖W − s·cb[k]‖²_H = const − 2s·(W H cb[k]^T) + s²·(cb[k] H cb[k]^T)
    # const не зависит от k → можно игнорировать в argmin.
    # 1) cb_H_cb [n_groups, K] = sum_de cb[k,d] H_j[d,e] cb[k,e]
    H_cb = torch.einsum('gde,ke->gkd', H_groups, cb)  # [n_groups, K, g]
    cb_H_cb = (H_cb * cb.unsqueeze(0)).sum(dim=-1)    # [n_groups, K]
    # 2) W_fp_H_groups [out, n_groups, g] = W_tgt_g @ H_groups
    W_H_groups = torch.einsum('ijd,jde->ije', W_tgt_g, H_groups)  # [out, n_groups, g]

    for start in range(0, out_f, row_chunk):
        end = min(start + row_chunk, out_f)
        c = end - start
        # dot[i, j, k] = W_H_groups[i, j, :] · cb[k, :]
        dot = W_H_groups[start:end] @ cb.T   # [c, n_groups, K]
        s_chunk = scale[start:end]            # [c]
        s_sq = (s_chunk * s_chunk).view(c, 1, 1)
        # score[i, j, k] = -2·s·dot + s²·cb_H_cb
        score = -2.0 * s_chunk.view(c, 1, 1) * dot + s_sq * cb_H_cb.unsqueeze(0)
        new_codes[start:end] = score.argmin(dim=-1).to(torch.int32)
        del dot, score
    del H_cb, cb_H_cb, W_H_groups
    torch.cuda.empty_cache()

    module.codes.copy_(new_codes.unsqueeze(-1))
    changed = (new_codes != old_codes).float().mean().item()

    W_dq_after = module.dequantize_weight().to(compute_dtype)
    diff_a = W_dq_after - W_target
    err_a = (diff_a @ H * diff_a).sum().item()

    return {
        "changed_fraction": changed,
        "hessian_err_before": err_b,
        "hessian_err_after": err_a,
        "err_reduce_frac": 1 - err_a / max(err_b, 1e-9),
        "n_codes": out_f * n_groups,
        "time_s": time.time() - t0,
    }


@torch.no_grad()
def p_step_hessian_full_model(
    student_model: nn.Module,
    fp_teacher,
    hessians: dict[str, torch.Tensor],
    target_adapter=None,
    row_chunk: int = 2,
    verbose: bool = True,
    max_modules: int | None = None,
) -> dict[str, dict]:
    """Hessian P-step для всех TrainableAQLinear / ResAQLinear.base в student.

    Args:
      student_model: с TrainableAQLinear / ResAQLinear(TrainableAQLinear)
      fp_teacher: FPTeacherLoader (CPU) для W_target
      hessians: {name: H [in, in]} (CPU)
      target_adapter: см. p_step.py:p_step_full_model
    """
    from aqlm_rnd.quant.trainable_linear import TrainableAQLinear
    from aqlm_rnd.decomp.res_aq import ResAQLinear

    modules_to_process: list = []
    for name, mod in student_model.named_modules():
        if isinstance(mod, TrainableAQLinear):
            modules_to_process.append((name, mod, mod))
        elif isinstance(mod, ResAQLinear) and isinstance(mod.base, TrainableAQLinear):
            modules_to_process.append((name, mod.base, mod))

    stats = {}
    n_done = 0
    t0 = time.time()
    total_changed = 0
    total_codes = 0
    for name, tlin, wrapper in modules_to_process:
        if max_modules is not None and n_done >= max_modules:
            break
        if not fp_teacher.has_weight(name):
            continue
        if name not in hessians:
            if verbose:
                print(f"  [skip] {name}: no hessian", flush=True)
            continue

        W_fp = fp_teacher.get_weight(name).to(
            device=tlin.codebooks.device, dtype=torch.float32, copy=True
        )
        if target_adapter is not None:
            W_target = target_adapter(name, wrapper, W_fp)
        else:
            W_target = W_fp
        H = hessians[name]

        s = reassign_codes_hessian(tlin, W_target, H, row_chunk=row_chunk)
        stats[name] = s
        total_changed += int(s["changed_fraction"] * s["n_codes"])
        total_codes += s["n_codes"]

        if verbose and (n_done < 3 or n_done % 30 == 0):
            print(f"  [{n_done:3d}] {name}: changed={s['changed_fraction']*100:.1f}% "
                  f"H-err {s['hessian_err_before']:.3g}→{s['hessian_err_after']:.3g} "
                  f"(reduce {s['err_reduce_frac']*100:.1f}%) {s['time_s']:.1f}s", flush=True)

        del W_fp, W_target, H
        torch.cuda.empty_cache()
        n_done += 1

    if verbose:
        print(f"  Hessian P-step done: {n_done} modules in {time.time()-t0:.1f}s, "
              f"overall changed {total_changed/max(1,total_codes)*100:.1f}%", flush=True)
    return stats
