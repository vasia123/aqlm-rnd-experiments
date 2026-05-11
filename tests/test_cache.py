"""Тесты teacher-cache reader-а. Используем синтетические шарды, без живой модели."""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from aqlm_rnd.losses.cache import TeacherCache, select_layers


def _make_fake_cache(tmp_path: Path, n_samples=8, seqlen=16, vocab=64, n_layers=4, hidden=32,
                    chunk=4, topk=8, save_hidden=True) -> Path:
    cache_dir = tmp_path / "fake_cache"
    cache_dir.mkdir()

    # Калибровочные input_ids
    calib = torch.randint(0, vocab, (n_samples, seqlen))
    torch.save(calib, cache_dir / "calibration_ids.pt")

    # Шарды
    for shard_idx, start in enumerate(range(0, n_samples, chunk)):
        end = min(start + chunk, n_samples)
        cs = end - start
        shard = {
            "topk_values": torch.randn(cs, seqlen, topk).to(torch.bfloat16),
            "topk_indices": torch.randint(0, vocab, (cs, seqlen, topk)).to(torch.int32),
        }
        if save_hidden:
            shard["hidden_states"] = torch.randn(n_layers + 1, cs, seqlen, hidden).to(torch.bfloat16)
        torch.save(shard, cache_dir / f"shard_{shard_idx:04d}.pt")

    metadata = {
        "model": "fake",
        "calib_dataset": "fake",
        "n_samples": n_samples,
        "seqlen": seqlen,
        "dtype": "bf16",
        "chunk_size": chunk,
        "topk_logits": topk,
        "save_hidden": save_hidden,
        "n_hidden_layers": n_layers,
        "hidden_size": hidden,
        "vocab_size": vocab,
    }
    with open(cache_dir / "metadata.json", "w") as f:
        json.dump(metadata, f)
    return cache_dir


def test_cache_basic_load(tmp_path):
    cache_dir = _make_fake_cache(tmp_path)
    cache = TeacherCache(cache_dir)
    assert len(cache) == 8
    assert cache.seqlen == 16
    assert cache.has_hidden is True


def test_cache_get_batch_returns_correct_shapes(tmp_path):
    cache_dir = _make_fake_cache(tmp_path, n_samples=8, seqlen=16, vocab=64,
                                  n_layers=4, hidden=32, chunk=4, topk=8)
    cache = TeacherCache(cache_dir)
    batch = cache.get_batch([0, 1, 5])
    assert batch.input_ids.shape == (3, 16)
    assert batch.topk_values.shape == (3, 16, 8)
    assert batch.topk_indices.shape == (3, 16, 8)
    assert batch.hidden_states.shape == (5, 3, 16, 32)  # [L+1, B, T, H]
    assert batch.logits is None


def test_cache_get_batch_cross_shard(tmp_path):
    """Семплы из разных шардов корректно собираются в один batch."""
    cache_dir = _make_fake_cache(tmp_path, n_samples=8, chunk=4)
    cache = TeacherCache(cache_dir)
    # индексы 0 (шард 0), 4 (шард 1), 7 (шард 1)
    batch = cache.get_batch([0, 4, 7])
    assert batch.input_ids.shape[0] == 3


def test_cache_iter_batches(tmp_path):
    cache_dir = _make_fake_cache(tmp_path, n_samples=8, chunk=4)
    cache = TeacherCache(cache_dir)
    batches = list(cache.iter_batches(batch_size=3, shuffle=False))
    sizes = [b.input_ids.shape[0] for b in batches]
    assert sizes == [3, 3, 2]


def test_cache_to_device(tmp_path):
    cache_dir = _make_fake_cache(tmp_path)
    cache = TeacherCache(cache_dir)
    batch = cache.get_batch([0, 1])
    batch_cpu = batch.to("cpu", torch.float32)
    assert batch_cpu.topk_values.dtype == torch.float32
    assert batch_cpu.topk_indices.dtype == torch.int32  # integer не кастится


def test_cache_round_trip_data_integrity(tmp_path):
    """Семпл, извлечённый через get_batch, совпадает с шардовым исходником."""
    cache_dir = _make_fake_cache(tmp_path, n_samples=4, chunk=2)
    raw_shard_0 = torch.load(cache_dir / "shard_0000.pt", weights_only=True)
    cache = TeacherCache(cache_dir)
    batch = cache.get_batch([1])  # это local_pos=1 в shard 0
    assert torch.allclose(
        batch.topk_values[0].float(),
        raw_shard_0["topk_values"][1].float(),
    )
    assert torch.equal(batch.topk_indices[0], raw_shard_0["topk_indices"][1])


# ---------- select_layers ----------

@pytest.mark.parametrize("n_total,points,expected_last", [
    (23, 4, 22),     # TinyLlama: 22 blocks + embed
    (33, 4, 32),     # Llama-7B: 32 blocks + embed
    (5, 1, 4),
    (5, 5, 4),
])
def test_select_layers_includes_last(n_total, points, expected_last):
    layers = select_layers(n_total, points)
    assert layers[-1] == expected_last
    assert len(layers) <= points + 1   # ≤points (sorted unique гарантирует)
    assert all(0 <= l < n_total for l in layers)


def test_select_layers_strictly_increasing():
    layers = select_layers(23, 4)
    assert all(layers[i] < layers[i+1] for i in range(len(layers)-1))


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(pytest.main([__file__, "-v"]))
