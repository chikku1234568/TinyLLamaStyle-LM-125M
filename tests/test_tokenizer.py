from tokenizer.tokenizer import Tokenizer


def _mini_tokenizer() -> Tokenizer:
    vocab = {i: bytes([i]) for i in range(256)}
    merges = [
        (b"l", b"o"),      # 256
        (b"lo", b"w"),     # 257
        (b" ", b"low"),    # 258
        (b"e", b"s"),      # 259
        (b"es", b"t"),     # 260
    ]
    for left, right in merges:
        vocab[len(vocab)] = left + right
    return Tokenizer(
        vocab=vocab,
        merges=merges,
        special_tokens=["<|endoftext|>", "<|endoftext|><|endoftext|>"],
    )


def test_empty_string():
    tok = _mini_tokenizer()
    assert tok.encode("") == []
    assert tok.decode([]) == ""


def test_special_tokens_single_id_and_longest_match():
    tok = _mini_tokenizer()
    eot = tok.bytes_to_id[b"<|endoftext|>"]
    double_eot = tok.bytes_to_id[b"<|endoftext|><|endoftext|>"]

    ids = tok.encode("low<|endoftext|>low<|endoftext|><|endoftext|>est")
    assert eot in ids
    assert double_eot in ids
    assert tok.decode(ids) == "low<|endoftext|>low<|endoftext|><|endoftext|>est"


def test_roundtrip_unicode_emoji_and_code():
    tok = _mini_tokenizer()
    samples = [
        "café naïve résumé — π ≈ 3.14",
        "🚀🔥🧠 hello world!",
        "def f(x: int) -> int:\n    return x * 2  # comment\n",
    ]
    for s in samples:
        ids = tok.encode(s)
        assert tok.decode(ids) == s


def test_encode_iterable():
    tok = _mini_tokenizer()
    chunks = ["low\n", " lowest<|endoftext|>", " test\n"]
    assert list(tok.encode_iterable(chunks)) == tok.encode("".join(chunks))
