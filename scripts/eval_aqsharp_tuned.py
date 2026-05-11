"""Eval Phase 2 Variant B: Hadamard-wrapped AQLM + tuned codebooks.

Загружает AQLM модель, оборачивает Hadamard, накладывает tuned codebooks/scales,
считает PPL.
"""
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
from aqlm_rnd.quant.trainable_linear import convert_aqlm_model_to_trainable
from aqlm_rnd.rotation.wrapper import wrap_all_quantized_linear


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--tuned-state", required=True)
    p.add_argument("--rotation-seed", type=int, default=42)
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
    # Тот же pipeline что в train: convert → wrap
    model, replaced = convert_aqlm_model_to_trainable(model)
    print(f"  converted {len(replaced)} QuantizedLinear")
    model, wrapped = wrap_all_quantized_linear(
        model, seed_base=args.rotation_seed, target_class_name="TrainableAQLinear",
    )
    print(f"  wrapped {len(wrapped)} in Hadamard rotation")

    # Apply tuned state (codebooks/scales)
    tuned = torch.load(args.tuned_state, map_location="cpu", weights_only=True)
    n_applied = 0
    for name, mod in model.named_modules():
        cb_key = f"{name}.codebooks"
        sc_key = f"{name}.scales"
        if cb_key in tuned and hasattr(mod, "codebooks"):
            mod.codebooks.copy_(tuned[cb_key].to(mod.codebooks.device, dtype=mod.codebooks.dtype))
            n_applied += 1
        if sc_key in tuned and hasattr(mod, "scales"):
            mod.scales.copy_(tuned[sc_key].to(mod.scales.device, dtype=mod.scales.dtype))
    print(f"  applied tuned state to {n_applied} modules")

    model.eval()
    results = {"base_model": args.base_model, "seqlen": args.seqlen,
               "rotation_seed": args.rotation_seed, "tuned": args.tuned_state}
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
