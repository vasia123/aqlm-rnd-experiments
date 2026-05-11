"""Eval joint training: AQLM + tuned codebooks + UV-residual."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from aqlm_rnd.data import EVAL_LOADERS
from aqlm_rnd.decomp.res_aq import ResAQLinear
from aqlm_rnd.quant.trainable_linear import (
    TrainableAQLinear,
    convert_aqlm_model_to_trainable,
)
sys.path.insert(0, str(ROOT / "scripts"))
from run_joint_kd_resaq import wrap_trainable_with_res_aq


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--tuned-state", required=True)
    ap.add_argument("--rank", type=int, default=16)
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
    model, wrapped = wrap_trainable_with_res_aq(
        model, rank=args.rank, init_scale=args.init_scale,
    )
    print(f"  wrapped {len(wrapped)} ResAQLinear(TrainableAQLinear)")

    state = torch.load(args.tuned_state, map_location="cpu", weights_only=True)
    applied = 0
    for name, mod in model.named_modules():
        if isinstance(mod, ResAQLinear):
            cb_key = f"{name}.base.codebooks"
            sc_key = f"{name}.base.scales"
            u_key = f"{name}.U"
            v_key = f"{name}.V"
            if cb_key in state:
                mod.base.codebooks.copy_(state[cb_key].to(mod.base.codebooks.device, dtype=mod.base.codebooks.dtype))
                mod.base.scales.copy_(state[sc_key].to(mod.base.scales.device, dtype=mod.base.scales.dtype))
                mod.U.copy_(state[u_key].to(mod.U.device, dtype=mod.U.dtype))
                mod.V.copy_(state[v_key].to(mod.V.device, dtype=mod.V.dtype))
                applied += 1
    print(f"  applied state to {applied} modules")
    model.eval()

    results = {"base_model": args.base_model, "rank": args.rank, "tuned": args.tuned_state}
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
