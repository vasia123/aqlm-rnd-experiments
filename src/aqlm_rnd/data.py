"""Загрузка калибровочных и evaluation датасетов в AQLM-совместимом формате.

Назначение: единая точка для воспроизводимого получения C4/Wikitext-2/Pajama
с фиксированным seed. Используется в:
  - scripts/build_teacher_cache.py (Phase 1)
  - scripts/eval_ppl.py (все фазы)
  - предстоящих training/quant scripts (Phase 1-4)

Не дублирует логику AQLM_upstream/src/datautils.py, а параллельна ей —
upstream использует другие сигнатуры и hardcoded paths.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from datasets import load_dataset


@dataclass
class CalibBatch:
    input_ids: torch.Tensor  # [B, T]
    source: str              # 'c4', 'wikitext2', 'pajama'
    seqlen: int


def load_c4_calib(tokenizer, seqlen: int, n_samples: int, seed: int = 0) -> torch.Tensor:
    """Стандартная AQLM/GPTQ калибровка из C4-train.

    Семплируем случайные окна seqlen из длинных документов. Совпадает по духу
    с AQLM_upstream/src/datautils.py:get_c4 (random_sample_seqlen).
    """
    ds = load_dataset(
        "allenai/c4",
        data_files={"train": "en/c4-train.00000-of-01024.json.gz"},
        split="train",
    )
    g = torch.Generator().manual_seed(seed)
    samples = []
    attempts = 0
    while len(samples) < n_samples and attempts < n_samples * 20:
        idx = int(torch.randint(0, len(ds), (1,), generator=g).item())
        text = ds[idx]["text"]
        enc = tokenizer(text, return_tensors="pt").input_ids[0]
        if enc.shape[0] < seqlen + 1:
            attempts += 1
            continue
        start = int(torch.randint(0, enc.shape[0] - seqlen, (1,), generator=g).item())
        samples.append(enc[start : start + seqlen])
        attempts += 1
    if len(samples) < n_samples:
        raise RuntimeError(f"only {len(samples)}/{n_samples} samples found in C4-shard")
    return torch.stack(samples, dim=0)


def load_wikitext2_eval(tokenizer, seqlen: int, split: str = "test") -> torch.Tensor:
    """Eval-режим: непрерывный текст, нарезанный на seqlen без overlap.
    Это стандарт для PPL-репорта в AQLM/GPTQ/QuIP.
    """
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(ds["text"])
    ids = tokenizer(text, return_tensors="pt").input_ids
    return ids  # [1, total_tokens]


def load_c4_eval(tokenizer, seqlen: int, n_samples: int = 256, seed: int = 0) -> torch.Tensor:
    """Eval на C4-validation. Конкатенация чанков до достижения seqlen*n_samples."""
    ds = load_dataset(
        "allenai/c4",
        data_files={"validation": "en/c4-validation.00000-of-00008.json.gz"},
        split="validation",
    )
    torch.manual_seed(seed)
    chunks, total = [], 0
    for ex in ds:
        ids = tokenizer(ex["text"], return_tensors="pt").input_ids
        if ids.shape[1] < 32:
            continue
        chunks.append(ids)
        total += ids.shape[1]
        if total >= seqlen * n_samples * 2:
            break
    return torch.cat(chunks, dim=1)


CALIB_LOADERS = {
    "c4": load_c4_calib,
}

EVAL_LOADERS = {
    "wikitext2": load_wikitext2_eval,
    "c4": load_c4_eval,
}
