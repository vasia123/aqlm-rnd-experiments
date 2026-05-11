"""Eval PV-cycle модели (codebooks + scales + codes + UV).

Расширение eval_joint.py: помимо codebooks/scales/U/V загружает и codes,
если они есть в state_dict (после P-step).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from aqlm_rnd.data import EVAL_LOADERS
from aqlm_rnd.decomp.res_aq import ResAQLinear
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
)
from run_joint_kd_resaq import wrap_trainable_with_res_aq


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--tuned-state", required=True)
    ap.add_argument("--use-uv", action="store_true")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--init-scale", type=float, default=1e-3)
    ap.add_argument("--datasets", nargs="+", default=["wikitext2"])
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print(f"Loading {args.base_model}...")
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map="cuda", low_cpu_mem_usage=True,
    )
    model, _ = convert_aqlm_model_to_trainable(model)

    if args.use_uv:
        model, wrapped = wrap_trainable_with_res_aq(
            model, rank=args.rank, init_scale=args.init_scale,
        )
        print(f"  wrapped {len(wrapped)} ResAQLinear")

    state = torch.load(args.tuned_state, map_location="cpu", weights_only=True)
    applied = 0
    codes_applied = 0
    for name, mod in model.named_modules():
        if args.use_uv and isinstance(mod, ResAQLinear):
            prefix = f"{name}.base"
            uv_prefix = name
            base = mod.base
            if f"{prefix}.codebooks" in state:
                base.codebooks.copy_(state[f"{prefix}.codebooks"].to(base.codebooks.device, dtype=base.codebooks.dtype))
                base.scales.copy_(state[f"{prefix}.scales"].to(base.scales.device, dtype=base.scales.dtype))
                if f"{prefix}.codes" in state:
                    base.codes.copy_(state[f"{prefix}.codes"].to(base.codes.device, dtype=base.codes.dtype))
                    codes_applied += 1
                mod.U.copy_(state[f"{uv_prefix}.U"].to(mod.U.device, dtype=mod.U.dtype))
                mod.V.copy_(state[f"{uv_prefix}.V"].to(mod.V.device, dtype=mod.V.dtype))
                applied += 1
        elif not args.use_uv and isinstance(mod, TrainableAQLinear):
            if f"{name}.codebooks" in state:
                mod.codebooks.copy_(state[f"{name}.codebooks"].to(mod.codebooks.device, dtype=mod.codebooks.dtype))
                mod.scales.copy_(state[f"{name}.scales"].to(mod.scales.device, dtype=mod.scales.dtype))
                if f"{name}.codes" in state:
                    mod.codes.copy_(state[f"{name}.codes"].to(mod.codes.device, dtype=mod.codes.dtype))
                    codes_applied += 1
                applied += 1
    print(f"  applied state to {applied} modules (codes: {codes_applied})")
    model.eval()

    results = {"base_model": args.base_model, "use_uv": args.use_uv,
               "rank": args.rank, "tuned": args.tuned_state}
    for name in args.datasets:
        ids = EVAL_LOADERS[name](tok, args.seqlen)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        n_seq = ids.shape[1] // args.seqlen
        nlls = []
        for i in range(n_seq):
            batch = ids[:, i * args.seqlen:(i + 1) * args.seqlen].to("cuda")
            out = model(batch, labels=batch)
            nlls.append(out.loss.float() * args.seqlen)
        ppl = math.exp(torch.stack(nlls).sum().item() / (n_seq * args.seqlen))
        results[f"ppl_{name}"] = ppl
        print(f"  PPL {name}: {ppl:.4f}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
