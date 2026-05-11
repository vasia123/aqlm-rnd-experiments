"""P-step для AQLM: пере-назначение codes (k-means re-assignment).

Это discrete-half PV-Tuning цикла:
  V-step (continuous): AdamW по codebooks/scales с KD-loss
  P-step (discrete):   argmin_k assignment кодов на target weight

Target weight W_target должен прийти от FP-teacher. На 8 GB VRAM FP teacher не помещается,
поэтому используется CPU-offload через FPTeacherLoader: один слой за раз привозится на GPU.

Только M=1 (single codebook), что соответствует AQLM-1x16 на Phi-3-mini.
Для M>1 требуется beam search (как в AQLM repo) — не реализован.

Для hybrid (codebooks + UV-residual), target = W_fp - UV (так чтобы AQ(W) + UV ≈ W_fp).
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn

from aqlm_rnd.quant.trainable_linear import TrainableAQLinear


@torch.no_grad()
def reassign_codes_for_module(
    module: TrainableAQLinear,
    W_target: torch.Tensor,
    row_chunk: int = 4,
    compute_dtype: torch.dtype = torch.float32,
) -> dict:
    """argmin_k assignment для одного TrainableAQLinear (M=1).

    Алгоритм:
      Для каждого (i, j): codes[i, j] = argmin_k ‖scale[i] · cb[k] - W_target[i, j*g:(j+1)*g]‖²
      Эквивалентно argmin_k (scale[i]² · ‖cb[k]‖² - 2·scale[i] · ⟨cb[k], target_group[i, j]⟩)

    Args:
      module: TrainableAQLinear, num_codebooks=1
      W_target: [out_features, in_features], on GPU, fp32 or matching dtype
      row_chunk: размер batch по out_features (контроль VRAM)

    Mutates: module.codes
    Returns: метрики {changed_fraction, frob_before, frob_after, time_s}
    """
    if module.num_codebooks != 1:
        raise NotImplementedError("P-step only supports num_codebooks=1 (AQLM 1x{B})")

    device = module.codebooks.device
    out_f, in_f = module.out_features, module.in_features
    g = module.in_group_size
    n_groups = module.n_groups
    K = module.codebook_size

    assert W_target.shape == (out_f, in_f), f"W_target shape {W_target.shape} vs ({out_f},{in_f})"
    W_target = W_target.to(device=device, dtype=compute_dtype, copy=False)
    # Reshape target → [out, n_groups, g]
    W_tgt_g = W_target.view(out_f, n_groups, g)

    # codebook: [K, g] на compute dtype
    cb = module.codebooks.squeeze(0).squeeze(1).to(compute_dtype)  # [K, g]
    cb_norm = (cb * cb).sum(dim=1)  # [K]

    # scales: [out, 1, 1, 1] → [out]
    scale = module.scales.view(out_f).to(compute_dtype)
    scale_sq = scale * scale  # [out]

    # frob_before: ‖W_dq - W_target‖
    W_dq_before = module.dequantize_weight().to(compute_dtype)
    frob_before = (W_dq_before - W_target).norm().item()
    del W_dq_before

    old_codes = module.codes.squeeze(-1).clone()  # [out, n_groups] int32
    new_codes = torch.empty_like(old_codes)

    t0 = time.time()
    for start in range(0, out_f, row_chunk):
        end = min(start + row_chunk, out_f)
        tgt_chunk = W_tgt_g[start:end]                  # [C, n_groups, g]
        s_chunk = scale[start:end]                       # [C]
        ssq_chunk = scale_sq[start:end]                  # [C]
        # ⟨cb[k], tgt[i,j]⟩ = tgt_chunk @ cb.T → [C, n_groups, K]
        dot = tgt_chunk @ cb.T                           # [C, n_groups, K]
        # score = s²·‖cb_k‖² - 2s·dot
        # broadcast: ssq [C,1,1] * cb_norm [K] → [C,1,K] ; 2 * s[C,1,1] * dot [C,ng,K]
        score = ssq_chunk.view(-1, 1, 1) * cb_norm.view(1, 1, K) - 2.0 * s_chunk.view(-1, 1, 1) * dot
        # argmin
        new_codes[start:end] = score.argmin(dim=-1).to(torch.int32)
        del dot, score
    torch.cuda.empty_cache()

    # Записать
    module.codes.copy_(new_codes.unsqueeze(-1))

    # changed fraction
    changed = (new_codes != old_codes).float().mean().item()

    # frob_after
    W_dq_after = module.dequantize_weight().to(compute_dtype)
    frob_after = (W_dq_after - W_target).norm().item()
    del W_dq_after

    return {
        "changed_fraction": changed,
        "frob_before": frob_before,
        "frob_after": frob_after,
        "n_codes": out_f * n_groups,
        "time_s": time.time() - t0,
    }


@torch.no_grad()
def p_step_full_model(
    student_model: nn.Module,
    fp_teacher,
    target_adapter=None,
    row_chunk: int = 4,
    verbose: bool = True,
    max_modules: int | None = None,
) -> dict[str, dict]:
    """P-step по всем TrainableAQLinear в student_model.

    Args:
      student_model: модель с TrainableAQLinear или ResAQLinear(TrainableAQLinear) внутри
      fp_teacher: FPTeacherLoader
      target_adapter: callable(name, module, W_fp_gpu) → W_target_gpu
        По умолчанию: identity (W_target = W_fp).
        Для hybrid AQ+UV передавать: lambda name, m, W: W - (m.U @ m.V).float()
      row_chunk: размер batch по out_features (8GB-safe значение зависит от слоя)
      max_modules: лимит на число модулей (для smoke-test)

    Returns: per-module метрики.
    """
    from aqlm_rnd.decomp.res_aq import ResAQLinear

    stats: dict[str, dict] = {}
    n_done = 0
    t0 = time.time()
    total_changed_codes = 0
    total_codes = 0

    # Собрать список (name, TrainableAQLinear) — для ResAQLinear берём .base
    modules_to_process: list[tuple[str, TrainableAQLinear, nn.Module]] = []
    for name, mod in student_model.named_modules():
        if isinstance(mod, TrainableAQLinear):
            modules_to_process.append((name, mod, mod))
        elif isinstance(mod, ResAQLinear) and isinstance(mod.base, TrainableAQLinear):
            modules_to_process.append((name, mod.base, mod))

    for name, tlin, wrapper in modules_to_process:
        if max_modules is not None and n_done >= max_modules:
            break
        if not fp_teacher.has_weight(name):
            if verbose:
                print(f"  [skip] {name} (no fp weight)")
            continue

        W_fp = fp_teacher.get_weight(name).to(device=tlin.codebooks.device, dtype=torch.float32, copy=True)

        if target_adapter is not None:
            W_target = target_adapter(name, wrapper, W_fp)
        else:
            W_target = W_fp

        s = reassign_codes_for_module(tlin, W_target, row_chunk=row_chunk)
        stats[name] = s
        total_changed_codes += int(s["changed_fraction"] * s["n_codes"])
        total_codes += s["n_codes"]

        if verbose and (n_done < 3 or n_done % 30 == 0):
            print(f"  [{n_done:3d}] {name}: changed={s['changed_fraction']*100:.1f}% "
                  f"frob {s['frob_before']:.3f}→{s['frob_after']:.3f} ({s['time_s']:.1f}s)")

        del W_fp, W_target
        torch.cuda.empty_cache()
        n_done += 1

    if verbose:
        overall_changed = total_changed_codes / max(1, total_codes)
        print(f"  P-step done: {n_done} modules in {time.time()-t0:.1f}s, "
              f"overall changed={overall_changed*100:.1f}%")
    return stats


def hybrid_target_adapter(name, wrapper, W_fp_gpu):
    """target_adapter для hybrid AQ+UV: target = W_fp - UV.

    Тогда после P-step AQ(W) ≈ W_fp - UV → AQ(W) + UV ≈ W_fp.
    """
    from aqlm_rnd.decomp.res_aq import ResAQLinear
    if isinstance(wrapper, ResAQLinear):
        # UV: U [out, r] @ V [r, in] = [out, in]
        uv = (wrapper.U.float() @ wrapper.V.float())
        return W_fp_gpu - uv
    return W_fp_gpu
