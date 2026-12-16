"""Byte-level BPE Tokenizer (CS336 A1 §2.6).

Merge-application logic inside `Tokenizer._encode_pretoken` is left for Srikar to implement.
"""

from collections.abc import Iterable, Iterator
import heapq
from pathlib import Path

import regex

from config import PAT
from tokenizer.train_bpe import load_bpe

_PAT_RE = regex.compile(PAT)


class Tokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ) -> None:
        self.vocab: dict[int, bytes] = dict(vocab)
        self.bytes_to_id: dict[bytes, int] = {v: k for k, v in self.vocab.items()}
        self.merges = list(merges)
        self.merge_ranks: dict[tuple[bytes, bytes], int] = {
            pair: rank for rank, pair in enumerate(self.merges)
        }

        self.special_tokens = list(special_tokens) if special_tokens else []
        for tok in self.special_tokens:
            tok_bytes = tok.encode("utf-8")
            if tok_bytes not in self.bytes_to_id:
                new_id = len(self.vocab)
                self.vocab[new_id] = tok_bytes
                self.bytes_to_id[tok_bytes] = new_id

        self._special_re = None
        if self.special_tokens:
            # Longest-first so overlapping special tokens match greedily
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            pattern = "|".join(regex.escape(t) for t in ordered)
            self._special_re = regex.compile(f"({pattern})")

    @classmethod
    def from_files(
        cls,
        vocab_filepath: str | Path,
        merges_filepath: str | Path,
        special_tokens: list[str] | None = None,
    ) -> "Tokenizer":
        vocab, merges = load_bpe(Path(vocab_filepath), Path(merges_filepath))
        return cls(vocab=vocab, merges=merges, special_tokens=special_tokens)

    
    def _encode_pretoken(self, token_bytes: bytes) -> list[int]:
        """Apply BPE merges using a min-heap and linked-list representation."""
        n = len(token_bytes)

        if n == 0:
            return []

        if n == 1:
            return [self.bytes_to_id[bytes([token_bytes[0]])]]

        # 1. Initialize one node per byte.
        pieces = [bytes([b]) for b in token_bytes]

        prev = [i - 1 for i in range(n)]
        nxt = [i + 1 for i in range(n)]
        nxt[-1] = -1

        alive = [True] * n

        # Incremented whenever a node's piece or outgoing link changes.
        version = [0] * n

        # Heap entries:
        # (merge_rank, left_index, right_index,
        #  left_version, right_version)
        heap = []

        def push_pair(i: int) -> None:
            """Add an adjacent mergeable pair to the heap."""

            if i == -1 or not alive[i]:
                return

            j = nxt[i]

            if j == -1:
                return

            pair = (pieces[i], pieces[j])
            rank = self.merge_ranks.get(pair)

            if rank is not None:
                heapq.heappush(
                    heap,
                    (rank, i, j, version[i], version[j])
                )

        # 2. Insert all initially mergeable adjacent pairs.
        for i in range(n - 1):
            push_pair(i)

        # 3. Repeatedly execute the highest-priority valid merge.
        while heap:

            rank, i, j, vi, vj = heapq.heappop(heap)

            # Lazy invalidation: discard outdated candidates.
            if not alive[i] or not alive[j]:
                continue

            if nxt[i] != j:
                continue

            if version[i] != vi or version[j] != vj:
                continue

            # Current adjacent pieces are still the intended pair.
            if self.merge_ranks.get((pieces[i], pieces[j])) != rank:
                continue

            # Identify neighboring nodes.
            p = prev[i]
            k = nxt[j]

            # 4. Merge j into i.
            pieces[i] = pieces[i] + pieces[j]

            # Remove j from the linked list.
            nxt[i] = k

            if k != -1:
                prev[k] = i

            alive[j] = False

            # Invalidate candidates involving modified nodes.
            version[i] += 1
            version[j] += 1

            # The outgoing pair from p may have changed because
            # the piece at i changed.
            push_pair(p)

            # A new outgoing pair may have formed at i.
            push_pair(i)

        # 5. Traverse the linked list to collect final token IDs.
        result = []
        i = 0

        while i != -1:
            result.append(self.bytes_to_id[pieces[i]])
            i = nxt[i]

        return result


    def encode(self, text: str) -> list[int]:
        if not text:
            return []

        ids: list[int] = []
        parts = self._special_re.split(text) if self._special_re else [text]
        special_set = set(self.special_tokens)

        for part in parts:
            if not part:
                continue
            if part in special_set:
                ids.append(self.bytes_to_id[part.encode("utf-8")])
            else:
                for match in _PAT_RE.finditer(part):
                    ids.extend(self._encode_pretoken(match.group(0).encode("utf-8")))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for chunk in iterable:
            yield from self.encode(chunk)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
