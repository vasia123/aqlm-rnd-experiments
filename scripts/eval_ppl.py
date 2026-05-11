"""PPL evaluator на Wikitext-2 и C4.

Работает и с FP-моделями, и с AQLM-квантованными (после конверсии в HF-формат).
Воспроизводимая методология AQLM/GPTQ: непрерывный конкатенированный текст,
sliding window длиной seqlen, без overlap.
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def get_wikitext2(tokenizer, seqlen: int, split: str = "test"):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(ds["text"])
    enc = tokenizer(text, return_tensors="pt")
    return enc.input_ids


def get_c4(tokenizer, seqlen: int, n_samples: int = 256, seed: int = 0):
    ds = load_dataset(
        "allenai/c4",
        data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        split="validation",
    )
    torch.manual_seed(seed)
    chunks = []
    total_len = 0
    for example in ds:
        ids = tokenizer(example["text"], return_tensors="pt").input_ids
        if ids.shape[1] < 32:
            continue
        chunks.append(ids)
        total_len += ids.shape[1]
        if total_len >= seqlen * n_samples * 2:
            break
    return torch.cat(chunks, dim=1)


@torch.no_grad()
def eval_ppl(model, input_ids: torch.Tensor, seqlen: int, device: str) -> float:
    model.eval()
    n_seq = input_ids.shape[1] // seqlen
    nlls = []
    for i in range(n_seq):
        batch = input_ids[:, i * seqlen : (i + 1) * seqlen].to(device)
        out = model(batch, labels=batch)
        loss = out.loss.float()
        nlls.append(loss * seqlen)
    return math.exp(torch.stack(nlls).sum().item() / (n_seq * seqlen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id or local path")
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--datasets", nargs="+", default=["wikitext2"])
    ap.add_argument("--dtype", choices=["fp16", "bf16", "fp32"], default="bf16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--c4-samples", type=int, default=256)
    ap.add_argument("--out", default=None, help="path to write JSON results")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="разрешить custom-code модели (Phi-3, gemma и пр.)")
    args = ap.parse_args()

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    print(f"Loading {args.model} ({args.dtype})...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=args.device,
        low_cpu_mem_usage=True,
        trust_remote_code=args.trust_remote_code,
    )
    print(f"  loaded in {time.time()-t0:.1f}s")

    results = {"model": args.model, "seqlen": args.seqlen, "dtype": args.dtype}
    for name in args.datasets:
        if name == "wikitext2":
            ids = get_wikitext2(tok, args.seqlen)
        elif name == "c4":
            ids = get_c4(tok, args.seqlen, args.c4_samples)
        else:
            raise ValueError(f"unknown dataset {name}")
        print(f"  {name}: {ids.shape[1]} tokens, {ids.shape[1] // args.seqlen} sequences")
        ppl = eval_ppl(model, ids, args.seqlen, args.device)
        results[f"ppl_{name}"] = ppl
        print(f"  PPL {name}: {ppl:.3f}")

    print(json.dumps(results, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
