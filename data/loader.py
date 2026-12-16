"""Memory-mapped shard data loader (CS336 A1 §5.1)."""

from pathlib import Path

import numpy as np
import torch


def load_shard(path: str | Path) -> np.ndarray:
    """Open a uint16 .bin shard via np.memmap without loading it into RAM."""
    return np.memmap(path, dtype=np.uint16, mode="r")


def get_batch(
    data: np.ndarray,
    batch_size: int,
    context_length: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (x, y) next-token prediction sequences of shape (B, T)."""
    max_start = len(data) - context_length
    if max_start <= 0:
        raise ValueError(
            f"Data length ({len(data)}) must exceed context_length ({context_length})."
        )

    starts = np.random.randint(0, max_start, size=batch_size)
    offsets = starts[:, None] + np.arange(context_length + 1)
    seqs = data[offsets].astype(np.int64)

    x = torch.from_numpy(seqs[:, :-1])
    y = torch.from_numpy(seqs[:, 1:])
    if device.startswith("cuda"):
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)
    return x, y


class ShardDataset:
    """Zero-copy multi-shard memmap dataset weighted by shard token length."""

    def __init__(self, shards_dir: Path, split: str = "train") -> None:
        paths = sorted(shards_dir.glob(f"{split}_*.bin"))
        if not paths:
            raise FileNotFoundError(f"No {split}_*.bin shards found in {shards_dir}")
        self.shards = [load_shard(p) for p in paths]
        self.lengths = np.array([len(s) for s in self.shards], dtype=np.int64)
        self.total_tokens = int(self.lengths.sum())

    def get_batch(
        self,
        batch_size: int,
        context_length: int,
        device: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        usable = self.lengths - context_length
        if np.any(usable <= 0):
            valid = np.where(usable > 0)[0]
            if len(valid) == 0:
                raise ValueError(f"All shards shorter than context_length + 1 ({context_length + 1}).")
            probs = usable[valid] / usable[valid].sum()
            chosen = np.random.choice(valid, size=batch_size, p=probs)
        else:
            probs = usable / usable.sum()
            chosen = np.random.choice(len(self.shards), size=batch_size, p=probs)

        # Sample one shard per step when uniform or gather across chosen shards
        x_list = np.empty((batch_size, context_length), dtype=np.int64)
        y_list = np.empty((batch_size, context_length), dtype=np.int64)
        for b, shard_idx in enumerate(chosen):
            shard = self.shards[int(shard_idx)]
            start = int(np.random.randint(0, len(shard) - context_length))
            seq = shard[start : start + context_length + 1].astype(np.int64)
            x_list[b] = seq[:-1]
            y_list[b] = seq[1:]

        x = torch.from_numpy(x_list)
        y = torch.from_numpy(y_list)
        if device.startswith("cuda"):
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
            y = y.to(device)
        return x, y
