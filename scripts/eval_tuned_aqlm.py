"""Eval AQLM-модели с применёнными tuned-codebooks/scales от KD-V-tune.

Использование:
  python scripts/eval_tuned_aqlm.py \\
    --base-model ISTA-DASLab/Phi-3-mini-4k-instruct-AQLM-1x16 \\
    --tuned-state results/sweep_kd_v_phi3/forward_kl.pt \\
    --datasets wikitext2 --seqlen 2048

Загружает оригинальную AQLM-модель (с её inference-CUDA kernel), накладывает
изменённые codebooks/scales поверх через state_dict-substitution, и считает PPL.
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


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base-model", required=True)
    p.add_argument("--tuned-state", required=True, help="path к .pt файлу с tuned codebooks/scales")
    p.add_argument("--datasets", nargs="+", default=["wikitext2"])
    p.add_argument("--seqlen", type=int, default=2048)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    p.add_argument("--trust-remote-code", action="store_true", default=True)
    p.add_argument("--out", default=None)
    return p.parse_args()


@torch.no_grad()
def apply_tuned_state(model, tuned_state: dict) -> int:
    """Подменить codebooks/scales в каждом QuantizedLinear на tuned-значения."""
    applied = 0
    for name, mod in model.named_modules():
        if type(mod).__name__ == "QuantizedLinear":
            cb_key = f"{name}.codebooks"
            sc_key = f"{name}.scales"
            if cb_key in tuned_state:
                mod.codebooks.copy_(tuned_state[cb_key].to(mod.codebooks.device, dtype=mod.codebooks.dtype))
                applied += 1
            if sc_key in tuned_state:
                mod.scales.copy_(tuned_state[sc_key].to(mod.scales.device, dtype=mod.scales.dtype))
    return applied


@torch.no_grad()
def eval_ppl(model, input_ids: torch.Tensor, seqlen: int, device: str) -> float:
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

    print(f"Loading base AQLM model {args.base_model}...")
    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, torch_dtype=dtype, trust_remote_code=args.trust_remote_code,
        device_map=args.device, low_cpu_mem_usage=True,
    )

    print(f"Loading tuned state {args.tuned_state}...")
    tuned_state = torch.load(args.tuned_state, map_location="cpu", weights_only=True)
    applied = apply_tuned_state(model, tuned_state)
    print(f"  applied tuned codebooks/scales to {applied} QuantizedLinear modules")

    results = {"base_model": args.base_model, "tuned_state": args.tuned_state, "seqlen": args.seqlen}
    for name in args.datasets:
        loader = EVAL_LOADERS[name]
        ids = loader(tok, args.seqlen)
        if ids.dim() == 1:
            ids = ids.unsqueeze(0)
        n_seq = ids.shape[1] // args.seqlen
        print(f"  {name}: {ids.shape[1]} tokens, {n_seq} sequences")
        ppl = eval_ppl(model, ids, args.seqlen, args.device)
        results[f"ppl_{name}"] = ppl
        print(f"  PPL {name}: {ppl:.4f}")

    print(json.dumps({k: v for k, v in results.items() if "ppl" in k}, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"saved → {args.out}")


if __name__ == "__main__":
    main()
