"""Regex pre-tokenization and special-token boundary splitting (CS336 A1 §2.4)."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import os
from typing import BinaryIO

import regex

from config import PAT

_PAT_RE = regex.compile(PAT)
_BYTE_TOKENS = tuple(bytes([i]) for i in range(256))


def split_on_special_tokens(text: str, special_tokens: list[str]) -> list[str]:
    """Split text on special tokens (longest-first) and drop the special tokens."""
    if not special_tokens:
        return [text] if text else []
    ordered = sorted(special_tokens, key=len, reverse=True)
    pattern = "|".join(regex.escape(tok) for tok in ordered)
    return [seg for seg in regex.split(pattern, text) if seg]


def pretokenize_text(text: str, special_tokens: list[str] | None = None) -> Counter[tuple[bytes, ...]]:
    """Pre-tokenize text into a Counter of byte-tuple pre-tokens, respecting special-token boundaries."""
    counts: Counter[tuple[bytes, ...]] = Counter()
    segments = split_on_special_tokens(text, special_tokens or [])
    for seg in segments:
        for match in _PAT_RE.finditer(seg):
            raw = match.group(0).encode("utf-8")
            counts[tuple(_BYTE_TOKENS[b] for b in raw)] += 1
    return counts


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """Chunk a binary file into byte offsets aligned to split_special_token boundaries."""
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    if desired_num_chunks <= 1 or file_size == 0:
        return [0, file_size]

    chunk_size = file_size // desired_num_chunks
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096
    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)
        while True:
            mini_chunk = file.read(mini_chunk_size)
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    return sorted(set(chunk_boundaries))


def _pretokenize_chunk(args: tuple[str, int, int, list[str]]) -> Counter[tuple[bytes, ...]]:
    path, start, end, special_tokens = args
    with open(path, "rb") as f:
        f.seek(start)
        text = f.read(end - start).decode("utf-8")
    return pretokenize_text(text, special_tokens)


def pretokenize_file(
    input_path: str,
    special_tokens: list[str],
    num_workers: int | None = None,
) -> Counter[tuple[bytes, ...]]:
    """Pre-tokenize a UTF-8 corpus file in parallel across special-token-aligned chunks."""
    workers = num_workers or max(1, (os.cpu_count() or 2) - 1)
    split_tok = (special_tokens[0] if special_tokens else "\n").encode("utf-8")

    with open(input_path, "rb") as f:
        boundaries = find_chunk_boundaries(f, workers, split_tok)

    tasks = [
        (input_path, start, end, special_tokens)
        for start, end in zip(boundaries[:-1], boundaries[1:])
        if end > start
    ]
    if len(tasks) <= 1 or workers == 1:
        total: Counter[tuple[bytes, ...]] = Counter()
        for t in tasks:
            total.update(_pretokenize_chunk(t))
        return total

    total = Counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(_pretokenize_chunk, tasks):
            total.update(part)
    return total
