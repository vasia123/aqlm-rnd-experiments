"""Smoke: P-step без V-step — проверить что Frobenius reassignment не ломает модель.

Если eval PPL ≤ baseline + 0.5, Frobenius P-step OK.
Если значительно хуже → как и SVD-init, Hessian-неосведомлённый P-step разрушает функционально.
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

from aqlm_rnd.quant.fp_teacher import FPTeacherLoader
from aqlm_rnd.quant.p_step import p_step_full_model
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True)
    ap.add_argument("--fp-teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--p-row-chunk", type=int, default=4)
    ap.add_argument("--max-modules", type=int, default=None, help="ограничение для smoke")
    args = ap.parse_args()

    out_path = Path(args.out); out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[{time.strftime('%H:%M:%S')}] loading student...")
    model = AutoModelForCausalLM.from_pretrained(
        args.student, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map="cuda", low_cpu_mem_usage=True,
    )
    model, _ = convert_aqlm_model_to_trainable(model)
    model.eval()

    print(f"[{time.strftime('%H:%M:%S')}] loading FP teacher on CPU...")
    fp = FPTeacherLoader(args.fp_teacher, dtype=torch.bfloat16)

    print(f"[{time.strftime('%H:%M:%S')}] running P-step...")
    p_stats = p_step_full_model(model, fp, target_adapter=None,
                                 row_chunk=args.p_row_chunk, verbose=True,
                                 max_modules=args.max_modules)
    fp.close()
    del fp

    # Aggregate
    n = len(p_stats)
    avg_changed = sum(s["changed_fraction"] for s in p_stats.values()) / max(1, n)
    avg_frob_before = sum(s["frob_before"] for s in p_stats.values()) / max(1, n)
    avg_frob_after = sum(s["frob_after"] for s in p_stats.values()) / max(1, n)
    print(f"\n  avg changed_fraction: {avg_changed*100:.2f}%")
    print(f"  avg frob: {avg_frob_before:.3f} → {avg_frob_after:.3f}  "
          f"(reduce {(1-avg_frob_after/avg_frob_before)*100:.1f}%)")

    # Save state
    state = {}
    for name, mod in model.named_modules():
        if isinstance(mod, TrainableAQLinear):
            state[f"{name}.codebooks"] = mod.codebooks.detach().cpu()
            state[f"{name}.scales"] = mod.scales.detach().cpu()
            state[f"{name}.codes"] = mod.codes.detach().cpu().to(torch.int32)
    torch.save(state, out_path.with_suffix(".pt"))

    summary = {
        "config": vars(args),
        "n_modules": n,
        "avg_changed_fraction": avg_changed,
        "avg_frob_before": avg_frob_before,
        "avg_frob_after": avg_frob_after,
        "per_module": p_stats,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{time.strftime('%H:%M:%S')}] saved → {out_path}")


if __name__ == "__main__":
    main()
