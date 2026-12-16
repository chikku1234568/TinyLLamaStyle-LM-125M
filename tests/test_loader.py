import numpy as np
import pytest
import torch

from data.loader import ShardDataset, get_batch, load_shard


def test_get_batch_shift_and_shapes(tmp_path):
    shard_path = tmp_path / "sample.bin"
    arr = np.arange(500, dtype=np.uint16)
    arr.tofile(shard_path)

    mm = load_shard(shard_path)
    assert mm.dtype == np.uint16

    x, y = get_batch(mm, batch_size=8, context_length=32, device="cpu")
    assert x.shape == (8, 32)
    assert y.shape == (8, 32)
    assert x.dtype == torch.int64
    assert y.dtype == torch.int64
    assert torch.equal(y, x + 1)
    assert int(y.max()) < 500


def test_get_batch_rejects_too_short_data(tmp_path):
    shard_path = tmp_path / "short.bin"
    np.arange(16, dtype=np.uint16).tofile(shard_path)
    mm = load_shard(shard_path)

    with pytest.raises(ValueError):
        get_batch(mm, batch_size=2, context_length=16, device="cpu")


def test_shard_dataset_multi_shard_sampling(tmp_path):
    s0 = np.arange(0, 100, dtype=np.uint16)
    s1 = np.arange(1000, 1150, dtype=np.uint16)
    (tmp_path / "train_000.bin").write_bytes(s0.tobytes())
    (tmp_path / "train_001.bin").write_bytes(s1.tobytes())

    ds = ShardDataset(tmp_path, split="train")
    assert ds.total_tokens == 250

    x, y = ds.get_batch(batch_size=12, context_length=16, device="cpu")
    assert x.shape == (12, 16)
    assert y.shape == (12, 16)
    assert x.dtype == torch.int64
    assert torch.equal(y, x + 1)
