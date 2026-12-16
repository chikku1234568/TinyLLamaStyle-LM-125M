import pytest

from tokenizer.pretokenize import pretokenize_file
from tokenizer.train_bpe import train_bpe


def _naive_train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]):
    pretoken_counts = pretokenize_file(input_path, special_tokens, num_workers=1)
    vocab = {i: bytes([i]) for i in range(256)}
    for tok in special_tokens:
        vocab[len(vocab)] = tok.encode("utf-8")
    merges = []
    for _ in range(vocab_size - len(vocab)):
        pair_counts = {}
        for pretoken, freq in pretoken_counts.items():
            for i in range(len(pretoken) - 1):
                p = (pretoken[i], pretoken[i + 1])
                pair_counts[p] = pair_counts.get(p, 0) + freq
        if not pair_counts:
            break
        a, b = max(pair_counts, key=lambda p: (pair_counts[p], p))
        new_counts = {}
        for pretoken, freq in pretoken_counts.items():
            out, i = [], 0
            while i < len(pretoken):
                if i < len(pretoken) - 1 and pretoken[i] == a and pretoken[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(pretoken[i])
                    i += 1
            t = tuple(out)
            new_counts[t] = new_counts.get(t, 0) + freq
        pretoken_counts = new_counts
        merges.append((a, b))
        vocab[len(vocab)] = a + b
    return vocab, merges


def test_train_bpe_hand_computed_with_tie_break(tmp_path):
    # "low low low low low lower lower widest widest widest newest newest newest newest newest newest"
    # Plus special token boundary that must never be merged.
    corpus = tmp_path / "tiny.txt"
    corpus.write_text(
        "low low low low low<|endoftext|>lower lower widest widest widest newest newest newest newest newest newest",
        encoding="utf-8",
    )

    vocab, merges = train_bpe(str(corpus), vocab_size=263, special_tokens=["<|endoftext|>"])

    assert len(vocab) == 263
    assert vocab[256] == b"<|endoftext|>"
    # First merge should be (b' ', b'n') or (b's', b't') depending on counts:
    # 'newest' appears 6x with leading space (' n','e','w','e','s','t') -> ('e','s')=9, ('s','t')=9 -> tie!
    # Lexicographically greater between (b'e', b's') and (b's', b't') is (b's', b't').
    assert merges[0] == (b"s", b"t")
    assert all(b"<|endoftext|>" not in left and b"<|endoftext|>" not in right for left, right in merges)


def test_train_bpe_rejects_too_small_vocab(tmp_path):
    corpus = tmp_path / "tiny.txt"
    corpus.write_text("abc", encoding="utf-8")
    with pytest.raises(ValueError):
        train_bpe(str(corpus), vocab_size=200, special_tokens=["<|endoftext|>"])


def test_incremental_matches_naive_on_overlapping_and_ties(tmp_path):
    corpus = tmp_path / "overlap.txt"
    corpus.write_text(
        "aaaa aaaaa abababa café café<|endoftext|>zzzz zzz ababababa low lower widest newest",
        encoding="utf-8",
    )
    inc_vocab, inc_merges = train_bpe(str(corpus), vocab_size=275, special_tokens=["<|endoftext|>"])
    ref_vocab, ref_merges = _naive_train_bpe(str(corpus), vocab_size=275, special_tokens=["<|endoftext|>"])
    assert inc_merges == ref_merges
    assert inc_vocab == ref_vocab
