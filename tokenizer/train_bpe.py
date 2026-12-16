"""Byte-level BPE training (CS336 A1 §2.4)."""

import argparse
from collections import defaultdict
import heapq
import json
import pickle
import time
from pathlib import Path

from config import BPE_SAMPLE_PATH, MERGES_PATH, SPECIAL_TOKENS, VOCAB_PATH, VOCAB_SIZE
from tokenizer.pretokenize import pretokenize_file


class _RevPair:
    """Wrapper so a min-heap breaks frequency ties by lexicographically greater byte pair."""

    __slots__ = ("pair",)

    def __init__(self, pair: tuple[bytes, bytes]) -> None:
        self.pair = pair

    def __lt__(self, other: "_RevPair") -> bool:
        return self.pair > other.pair

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _RevPair) and self.pair == other.pair


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str],
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """Train a byte-level BPE tokenizer from `input_path`.

    Returns:
        vocab: mapping from token id (0 .. vocab_size - 1) to token bytes.
               Starts with the 256 single bytes (0..255), followed by `special_tokens`,
               followed by learned merges in creation order.
        merges: list of `(left_bytes, right_bytes)` pairs in merge-creation order.
    """
    pretoken_counts = pretokenize_file(input_path, special_tokens)

    # Initial vocabulary: 256 byte tokens + special tokens
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")

    merges: list[tuple[bytes, bytes]] = []
    num_merges = vocab_size - len(vocab)
    if num_merges < 0:
        raise ValueError(f"vocab_size ({vocab_size}) < base vocab ({len(vocab)})")

    
    # Incremental BPE merge loop using pair -> word_ids index + lazy max-heap
    words: list[list[bytes]] = []
    freqs: list[int] = []
    pair_counts: dict[tuple[bytes, bytes], int] = defaultdict(int)
    pair_to_wids: dict[tuple[bytes, bytes], set[int]] = defaultdict(set)

    for wid, (pretoken, freq) in enumerate(pretoken_counts.items()):
        word = list(pretoken)
        words.append(word)
        freqs.append(freq)
        for i in range(len(word) - 1):
            pair = (word[i], word[i + 1])
            pair_counts[pair] += freq
            pair_to_wids[pair].add(wid)

    heap: list[tuple[int, _RevPair]] = [
        (-count, _RevPair(pair)) for pair, count in pair_counts.items() if count > 0
    ]
    heapq.heapify(heap)

    for _ in range(num_merges):
        best_pair: tuple[bytes, bytes] | None = None
        while heap:
            neg_count, rev_pair = heapq.heappop(heap)
            count = -neg_count
            pair = rev_pair.pair
            if count > 0 and pair_counts.get(pair, 0) == count:
                best_pair = pair
                break

        if best_pair is None:
            break

        a, b = best_pair
        ab = a + b
        affected_wids = list(pair_to_wids.pop(best_pair, ()))
        changed_pairs: set[tuple[bytes, bytes]] = set()

        for wid in affected_wids:
            word = words[wid]
            freq = freqs[wid]

            # Subtract old adjacent pairs for this word
            for i in range(len(word) - 1):
                p = (word[i], word[i + 1])
                new_c = pair_counts[p] - freq
                if new_c <= 0:
                    pair_counts.pop(p, None)
                else:
                    pair_counts[p] = new_c
                wids_set = pair_to_wids.get(p)
                if wids_set is not None:
                    wids_set.discard(wid)
                    if not wids_set:
                        pair_to_wids.pop(p, None)
                changed_pairs.add(p)

            # Merge (a, b) -> ab left-to-right
            new_word: list[bytes] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(ab)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            words[wid] = new_word

            # Add new adjacent pairs for the merged word
            for i in range(len(new_word) - 1):
                p = (new_word[i], new_word[i + 1])
                pair_counts[p] += freq
                pair_to_wids[p].add(wid)
                changed_pairs.add(p)

        for p in changed_pairs:
            c = pair_counts.get(p, 0)
            if c > 0:
                heapq.heappush(heap, (-c, _RevPair(p)))

        merges.append((a, b))
        vocab[len(vocab)] = ab

    return vocab, merges


def save_bpe(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    vocab_path: Path = VOCAB_PATH,
    merges_path: Path = MERGES_PATH,
) -> None:
    """Save vocab (JSON via latin-1 reversible mapping or list of base64/hex) and merges (pickle)."""
    vocab_path.parent.mkdir(parents=True, exist_ok=True)
    # Store id -> list[int] (raw byte values) in JSON for lossless human-inspectable serialization
    serializable_vocab = {str(idx): list(tok_bytes) for idx, tok_bytes in vocab.items()}
    vocab_path.write_text(json.dumps(serializable_vocab), encoding="utf-8")
    with open(merges_path, "wb") as f:
        pickle.dump(merges, f)


def load_bpe(
    vocab_path: Path = VOCAB_PATH,
    merges_path: Path = MERGES_PATH,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    raw_vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    vocab = {int(k): bytes(v) for k, v in raw_vocab.items()}
    with open(merges_path, "rb") as f:
        merges = pickle.load(f)
    return vocab, merges


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train 32k byte-level BPE tokenizer.")
    parser.add_argument("--input", type=Path, default=BPE_SAMPLE_PATH)
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--vocab-out", type=Path, default=VOCAB_PATH)
    parser.add_argument("--merges-out", type=Path, default=MERGES_PATH)
    args = parser.parse_args()

    t0 = time.perf_counter()
    vocab, merges = train_bpe(str(args.input), args.vocab_size, SPECIAL_TOKENS)
    elapsed = time.perf_counter() - t0
    save_bpe(vocab, merges, args.vocab_out, args.merges_out)
    print(f"Trained {len(vocab)} vocab tokens ({len(merges)} merges) in {elapsed:.1f}s")
