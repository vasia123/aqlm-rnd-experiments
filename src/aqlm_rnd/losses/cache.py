"""Reader для teacher-cache, созданного `scripts/build_teacher_cache.py`.

Структура cache:
  <cache_dir>/
    metadata.json              — параметры дампа
    calibration_ids.pt          — [N, seqlen] input_ids
    shard_0000.pt, shard_0001.pt, ... — словари с topk_values/indices и optional hidden_states

Назначение: вернуть batched teacher-signals по индексам calibration-sequence,
не загружая весь teacher в память во время PV-Tuning.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import torch


@dataclass
class TeacherBatch:
    """Сигналы teacher для одного батча student-forward.

    Поля совпадают с тем, что лежит в shard-файле; не все обязательны.
    """
    input_ids: torch.Tensor                          # [B, T]
    topk_values: torch.Tensor | None = None          # [B, T, K] bf16
    topk_indices: torch.Tensor | None = None         # [B, T, K] int32
    logits: torch.Tensor | None = None               # [B, T, V] bf16 (если полные)
    hidden_states: torch.Tensor | None = None        # [L+1, B, T, H] bf16

    def to(self, device, dtype: torch.dtype | None = None) -> "TeacherBatch":
        def _mv(x):
            if x is None:
                return None
            if dtype is not None and x.is_floating_point():
                return x.to(device=device, dtype=dtype)
            return x.to(device=device)
        return TeacherBatch(
            input_ids=_mv(self.input_ids),
            topk_values=_mv(self.topk_values),
            topk_indices=_mv(self.topk_indices),
            logits=_mv(self.logits),
            hidden_states=_mv(self.hidden_states),
        )


class TeacherCache:
    """Доступ к шардированному teacher-cache.

    Жадно держит в памяти весь индекс шардов (легко: O(N) метаданных),
    но шарды грузит по требованию через `__getitem__` или `iter_batches`.
    """

    def __init__(self, cache_dir: str | Path):
        self.dir = Path(cache_dir)
        with open(self.dir / "metadata.json") as f:
            self.metadata: dict = json.load(f)
        self.input_ids: torch.Tensor = torch.load(
            self.dir / "calibration_ids.pt", map_location="cpu", weights_only=True
        )
        self.n_samples: int = self.metadata["n_samples"]
        self.seqlen: int = self.metadata["seqlen"]
        self.chunk_size: int = self.metadata["chunk_size"]
        self.has_hidden: bool = self.metadata.get("save_hidden", False)
        self.topk_logits: int = self.metadata.get("topk_logits", 0)

        # Маппинг sample-index → shard-file
        self._shard_paths = sorted(self.dir.glob("shard_*.pt"))
        assert len(self._shard_paths) == (self.n_samples + self.chunk_size - 1) // self.chunk_size, \
            f"shard count mismatch: expected {(self.n_samples + self.chunk_size - 1) // self.chunk_size}, " \
            f"got {len(self._shard_paths)}"

    def __len__(self) -> int:
        return self.n_samples

    def _load_shard(self, shard_idx: int) -> dict:
        return torch.load(self._shard_paths[shard_idx], map_location="cpu", weights_only=True)

    def get_batch(self, indices: list[int] | torch.Tensor) -> TeacherBatch:
        """Собрать TeacherBatch по выбранным индексам.

        Эффективно если индексы из небольшого числа шардов (типично — последовательные).
        """
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        # Группировка по shard
        by_shard: dict[int, list[tuple[int, int]]] = {}
        for i, idx in enumerate(indices):
            s = idx // self.chunk_size
            local = idx % self.chunk_size
            by_shard.setdefault(s, []).append((i, local))

        # Подготовка контейнеров
        B = len(indices)
        ids_out = self.input_ids[torch.as_tensor(indices)]
        topk_v, topk_i, logits, hiddens = None, None, None, None

        for shard_idx, items in by_shard.items():
            shard = self._load_shard(shard_idx)
            for batch_pos, local_pos in items:
                if "topk_values" in shard:
                    if topk_v is None:
                        topk_v = torch.empty(
                            (B, *shard["topk_values"].shape[1:]),
                            dtype=shard["topk_values"].dtype,
                        )
                        topk_i = torch.empty(
                            (B, *shard["topk_indices"].shape[1:]),
                            dtype=shard["topk_indices"].dtype,
                        )
                    topk_v[batch_pos] = shard["topk_values"][local_pos]
                    topk_i[batch_pos] = shard["topk_indices"][local_pos]
                if "logits" in shard:
                    if logits is None:
                        logits = torch.empty(
                            (B, *shard["logits"].shape[1:]),
                            dtype=shard["logits"].dtype,
                        )
                    logits[batch_pos] = shard["logits"][local_pos]
                if "hidden_states" in shard:
                    hs = shard["hidden_states"]  # [L+1, chunk, T, H]
                    if hiddens is None:
                        hiddens = torch.empty(
                            (hs.shape[0], B, *hs.shape[2:]),
                            dtype=hs.dtype,
                        )
                    hiddens[:, batch_pos] = hs[:, local_pos]
        return TeacherBatch(
            input_ids=ids_out,
            topk_values=topk_v,
            topk_indices=topk_i,
            logits=logits,
            hidden_states=hiddens,
        )

    def iter_batches(self, batch_size: int, shuffle: bool = False, seed: int = 0) -> Iterator[TeacherBatch]:
        """Линейный обход (или перетасованный) калибровочной выборки."""
        order = list(range(self.n_samples))
        if shuffle:
            g = torch.Generator().manual_seed(seed)
            order = torch.randperm(self.n_samples, generator=g).tolist()
        for start in range(0, self.n_samples, batch_size):
            yield self.get_batch(order[start : start + batch_size])


def select_layers(n_total: int, points: int = 4) -> list[int]:
    """Стандартные точки для feature-KD: равномерно по глубине + last.

    Пример: n_total=22 hidden_states (TinyLlama: embed + 22 blocks + final = 23),
    points=4 → [5, 11, 17, 22]
    """
    assert points >= 1
    if points == 1:
        return [n_total - 1]
    step = (n_total - 1) / points
    layers = sorted(set(int(round((k + 1) * step)) for k in range(points)))
    # Гарантия что last в наборе
    if layers[-1] != n_total - 1:
        layers[-1] = n_total - 1
    return layers
