"""Eval ResAQ: AQLM модель + applied tuned U/V."""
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
from aqlm_rnd.decomp.res_aq import ResAQLinear, wrap_quantized_with_res_aq


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--tuned-state", required=True)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--datasets", nargs="+", default=["wikitext2"])
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    print(f"Loading {args.base_model}...")
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=torch.bfloat16, trust_remote_code=True,
        device_map=args.device, low_cpu_mem_usage=True,
    )
    model, replaced = wrap_quantized_with_res_aq(model, rank=args.rank)
    print(f"  wrapped {len(replaced)} ResAQLinear")

    tuned = torch.load(args.tuned_state, map_location="cpu", weights_only=True)
    applied = 0
    for name, mod in model.named_modules():
        if isinstance(mod, ResAQLinear):
            u_key, v_key = f"{name}.U", f"{name}.V"
            if u_key in tuned:
                mod.U.copy_(tuned[u_key].to(mod.U.device, dtype=mod.U.dtype))
                mod.V.copy_(tuned[v_key].to(mod.V.device, dtype=mod.V.dtype))
                applied += 1
    print(f"  applied U/V to {applied} ResAQLinear")
    model.eval()

    results = {"base_model": args.base_model, "rank": args.rank,
               "tuned": args.tuned_state, "seqlen": args.seqlen}
    for name in args.datasets:
        ids = EVAL_LOADERS[name](tok, args.seqlen)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        n_seq = ids.shape[1] // args.seqlen
        nlls = []
        for i in range(n_seq):
            batch = ids[:, i * args.seqlen:(i + 1) * args.seqlen].to(args.device)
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
