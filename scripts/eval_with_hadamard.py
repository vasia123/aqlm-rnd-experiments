"""Eval AQLM модели с Hadamard rotation wrapper (Phase 2 Variant A).

Это null-hypothesis тест: codebooks не учитывают rotation,
ожидаем ухудшение PPL.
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
from aqlm_rnd.rotation.wrapper import wrap_all_quantized_linear


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--datasets", nargs="+", default=["wikitext2"])
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--device", default="cuda")
    p.add_argument("--trust-remote-code", action="store_true", default=True)
    p.add_argument("--out", default=None)
    p.add_argument("--no-rotation", action="store_true", help="отключить rotation (sanity)")
    return p.parse_args()


@torch.no_grad()
def eval_ppl(model, input_ids, seqlen, device):
    model.eval()
    n_seq = input_ids.shape[1] // seqlen
    nlls = []
    for i in range(n_seq):
        batch = input_ids[:, i * seqlen:(i + 1) * seqlen].to(device)
        out = model(batch, labels=batch)
        nlls.append(out.loss.float() * seqlen)
    return math.exp(torch.stack(nlls).sum().item() / (n_seq * seqlen))


def main():
    args = parse_args()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]

    print(f"Loading {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, trust_remote_code=args.trust_remote_code,
        device_map=args.device, low_cpu_mem_usage=True,
    )

    if not args.no_rotation:
        print(f"Wrapping QuantizedLinear with Hadamard (seed_base={args.seed})...")
        model, wrapped = wrap_all_quantized_linear(model, seed_base=args.seed)
        print(f"  wrapped {len(wrapped)} modules")
    else:
        print("(no-rotation: bare model eval)")

    results = {"model": args.model, "seqlen": args.seqlen, "seed": args.seed, "rotation": not args.no_rotation}
    for name in args.datasets:
        ids = EVAL_LOADERS[name](tok, args.seqlen)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        n_seq = ids.shape[1] // args.seqlen
        print(f"  {name}: {n_seq} sequences")
        ppl = eval_ppl(model, ids, args.seqlen, args.device)
        results[f"ppl_{name}"] = ppl
        print(f"  PPL {name}: {ppl:.4f}")

    print(json.dumps({k: v for k, v in results.items() if "ppl" in k or k == "rotation"}, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
