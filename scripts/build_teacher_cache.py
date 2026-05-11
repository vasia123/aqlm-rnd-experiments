"""Создание teacher-cache для KD-PV (Phase 1).

Прогоняет FP-модель по калибровочному корпусу и сохраняет:
  - logits (или top-k logits для экономии диска)
  - per-block hidden states (для feature-level KD)

Формат: shards по `chunk_size` сэмплов, torch.save в bfloat16.
На 8 ГБ teacher offload-ится через device_map='auto' (FP-модель + activations).
"""
import argparse
import json
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_calibration(name: str, tokenizer, seqlen: int, n_samples: int, seed: int = 0):
    """Стандартный AQLM/GPTQ-style калибровочный набор."""
    if name == "c4":
        ds = load_dataset(
            "allenai/c4",
            data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
            split="train",
        )
        torch.manual_seed(seed)
        chunks, total = [], 0
        for ex in ds:
            ids = tokenizer(ex["text"], return_tensors="pt").input_ids
            if ids.shape[1] < seqlen:
                continue
            # обрезаем по seqlen
            chunks.append(ids[:, :seqlen])
            total += 1
            if total >= n_samples:
                break
        return torch.cat(chunks, dim=0)  # [n_samples, seqlen]
    elif name == "wikitext2":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n\n".join(ds["text"])
        ids = tokenizer(text, return_tensors="pt").input_ids[0]
        n_full = ids.shape[0] // seqlen
        ids = ids[: n_full * seqlen].view(n_full, seqlen)
        return ids[:n_samples]
    else:
        raise ValueError(f"unknown calibration dataset {name}")


@torch.no_grad()
def build_cache(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.dtype]
    print(f"Loading teacher {args.model} ({args.dtype})...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=dtype,
        device_map=args.device,
        low_cpu_mem_usage=True,
        attn_implementation="eager",  # для совместимости при extract hidden_states
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()
    print(f"  teacher loaded in {time.time()-t0:.1f}s")

    print(f"Loading calibration ({args.calib_dataset}, {args.n_samples} × {args.seqlen})...")
    calib = load_calibration(args.calib_dataset, tok, args.seqlen, args.n_samples, args.seed)
    print(f"  shape: {tuple(calib.shape)}")

    # сохраняем токены отдельно — будут переиспользоваться в student forward
    torch.save(calib, out_dir / "calibration_ids.pt")

    # шардирование
    n = calib.shape[0]
    chunk = args.chunk_size
    metadata = {
        "model": args.model,
        "calib_dataset": args.calib_dataset,
        "n_samples": n,
        "seqlen": args.seqlen,
        "dtype": args.dtype,
        "chunk_size": chunk,
        "topk_logits": args.topk_logits,
        "save_hidden": args.save_hidden,
        "hidden_layers": args.hidden_layers,
        "n_hidden_layers": model.config.num_hidden_layers,
        "hidden_size": model.config.hidden_size,
        "vocab_size": model.config.vocab_size,
    }

    print(f"Building cache (chunk_size={chunk}, topk_logits={args.topk_logits}, save_hidden={args.save_hidden})...")
    for shard_idx, start in enumerate(range(0, n, chunk)):
        end = min(start + chunk, n)
        batch = calib[start:end].to(args.device)
        out = model(batch, output_hidden_states=args.save_hidden, return_dict=True)

        shard: dict[str, torch.Tensor] = {}
        if args.topk_logits > 0:
            # top-k logits per token — экономит x100 диск vs полные logits
            topk = torch.topk(out.logits, args.topk_logits, dim=-1)
            shard["topk_values"] = topk.values.to(torch.bfloat16).cpu()
            shard["topk_indices"] = topk.indices.to(torch.int32).cpu()
        else:
            shard["logits"] = out.logits.to(torch.bfloat16).cpu()

        if args.save_hidden:
            # out.hidden_states: tuple of (n_layers+1) × [B, T, H]
            # Если --hidden-layers, сохраняем только указанные индексы (n_layers+1 max).
            if args.hidden_layers:
                indices = [int(i) for i in args.hidden_layers]
            else:
                indices = list(range(len(out.hidden_states)))
            hs = torch.stack([out.hidden_states[i].to(torch.bfloat16).cpu() for i in indices], dim=0)
            shard["hidden_states"] = hs
            shard["hidden_layer_indices"] = torch.tensor(indices, dtype=torch.int32)

        torch.save(shard, out_dir / f"shard_{shard_idx:04d}.pt")
        print(f"  shard {shard_idx}: tokens {start}-{end} saved")

        del out, shard
        torch.cuda.empty_cache()

    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"Done. Metadata: {out_dir / 'metadata.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="output directory for shards")
    ap.add_argument("--calib-dataset", default="c4", choices=["c4", "wikitext2"])
    ap.add_argument("--n-samples", type=int, default=1024)
    ap.add_argument("--seqlen", type=int, default=2048)
    ap.add_argument("--chunk-size", type=int, default=8, help="sequences per shard")
    ap.add_argument("--topk-logits", type=int, default=128,
                    help="if >0, store only top-k logits per token (saves disk)")
    ap.add_argument("--save-hidden", action="store_true",
                    help="also save per-layer hidden states (heavy on disk)")
    ap.add_argument("--hidden-layers", nargs="+", default=None,
                    help="if set with --save-hidden, save only these layer indices (e.g., 8 16 24 32)")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="bf16")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()
    build_cache(args)


if __name__ == "__main__":
    main()
