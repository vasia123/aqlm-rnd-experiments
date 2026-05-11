"""SVD-init для U/V ResAQLinear из residual error (W_fp - W_aqlm).

Идея: вместо random init UV ≈ noise, инициализируем top-r SVD от residual,
тогда UV сразу аппроксимирует quantization error. Sweet spot достигается за меньше шагов.

Memory-efficient через FPTeacherLoader (CPU offload):
  - FP teacher держится на CPU (~3.8 GB в bf16)
  - один слой загружается на GPU за раз (~50 MB), SVD, free.

Используется до запуска joint training.
"""
from __future__ import annotations

import gc
import time

import torch
import torch.nn as nn

from aqlm_rnd.decomp.res_aq import ResAQLinear
from aqlm_rnd.quant.fp_teacher import FPTeacherLoader
from aqlm_rnd.quant.trainable_linear import TrainableAQLinear


@torch.no_grad()
def svd_init_uv(
    student_model: nn.Module,
    fp_teacher: FPTeacherLoader,
    device: str = "cuda",
    verbose: bool = True,
) -> dict[str, dict]:
    """Инициализирует U, V каждого ResAQLinear через top-r SVD от residual.

    residual = W_fp - W_aqlm  ∈ [out, in]
    SVD: residual = U_full · diag(S) · V_full^T
    Take top-r: U_init = U_full[:, :r] · sqrt(S[:r]);  V_init = sqrt(S[:r]).unsqueeze(1) · V_full[:r, :]
    Тогда U · V ≈ top-r best-rank approximation of residual.

    Returns: per-module метрики {name: {'frob_residual', 'frob_residual_after', 'rank', 'sv_top'}}
    """
    stats: dict[str, dict] = {}
    n_done = 0
    t0 = time.time()

    for name, mod in student_model.named_modules():
        if not isinstance(mod, ResAQLinear):
            continue
        if not fp_teacher.has_weight(name):
            if verbose:
                print(f"  [skip] {name} (no matching FP weight)")
            continue

        # Получить W_aqlm (dequantize на GPU)
        base = mod.base
        if isinstance(base, TrainableAQLinear):
            W_aq = base.dequantize_weight().to(device=device, dtype=torch.float32)
        else:
            # обычный Linear или QuantizedLinear (forward по identity)
            # fallback: используем eye-trick
            raise NotImplementedError(f"base type {type(base).__name__} not supported")

        # Загрузить W_fp с CPU
        W_fp_cpu = fp_teacher.get_weight(name)
        if W_fp_cpu.shape != W_aq.shape:
            raise RuntimeError(f"shape mismatch for {name}: fp={tuple(W_fp_cpu.shape)} aq={tuple(W_aq.shape)}")
        W_fp = W_fp_cpu.to(device=device, dtype=torch.float32, copy=True)

        residual = W_fp - W_aq
        frob_resid = residual.norm().item()

        # SVD на float32 GPU. shape [out, in]
        # Phi-3-mini: out до 9216, in до 9216. SVD ~50 ms на 4060.
        U_full, S, Vt = torch.linalg.svd(residual, full_matrices=False)
        r = mod.rank
        S_top = S[:r]
        # U_init: [out, r], V_init: [r, in]
        s_sqrt = S_top.clamp(min=0).sqrt()
        U_init = U_full[:, :r] * s_sqrt.unsqueeze(0)
        V_init = s_sqrt.unsqueeze(1) * Vt[:r, :]

        # Записать в module (bfloat16)
        mod.U.data.copy_(U_init.to(mod.U.dtype))
        mod.V.data.copy_(V_init.to(mod.V.dtype))

        # Расчёт оставшейся ошибки после top-r аппроксимации
        # ‖residual - U·V‖_F^2 = Σ_{i>r} S_i^2
        if S.numel() > r:
            frob_after = S[r:].pow(2).sum().sqrt().item()
        else:
            frob_after = 0.0

        stats[name] = {
            "rank": r,
            "frob_residual": frob_resid,
            "frob_residual_after": frob_after,
            "sv_top_3": S_top[:3].tolist() if r >= 3 else S_top.tolist(),
            "shape": tuple(W_fp.shape),
        }
        if verbose and n_done < 4:
            print(f"  [{name}] frob {frob_resid:.4f} → {frob_after:.4f} "
                  f"(top-3 SV: {[f'{s:.3g}' for s in stats[name]['sv_top_3']]})")
        elif verbose and n_done == 4:
            print(f"  ...")

        # Освободить
        del W_fp, W_aq, residual, U_full, S, Vt, S_top, s_sqrt, U_init, V_init
        torch.cuda.empty_cache()
        n_done += 1

    if verbose:
        print(f"  SVD-init done: {n_done} modules in {time.time()-t0:.1f}s")
    gc.collect()
    return stats
