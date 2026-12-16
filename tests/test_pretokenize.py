from collections import Counter

from tokenizer.pretokenize import pretokenize_file, pretokenize_text, split_on_special_tokens


def test_split_on_special_tokens_no_cross_boundary():
    text = "hello world<|endoftext|>next doc<|im_start|>hi"
    segs = split_on_special_tokens(text, ["<|endoftext|>", "<|im_start|>"])
    assert segs == ["hello world", "next doc", "hi"]


def test_split_longest_special_token_first():
    text = "a<|endoftext|><|endoftext|>b<|end|>c"
    segs = split_on_special_tokens(text, ["<|end|>", "<|endoftext|>"])
    assert segs == ["a", "b", "c"]


def test_pretokenize_special_tokens_not_counted():
    counts = pretokenize_text("low low<|endoftext|>low", ["<|endoftext|>"])
    assert counts == Counter({
        (b"l", b"o", b"w"): 2,
        (b" ", b"l", b"o", b"w"): 1,
    })


def test_pretokenize_file_parallel_matches_serial(tmp_path):
    sample = tmp_path / "sample.txt"
    docs = [f"Doc {i}: don't split Unicode café 🚀 12345!" for i in range(50)]
    sample.write_text("<|endoftext|>".join(docs), encoding="utf-8")

    serial = pretokenize_file(str(sample), ["<|endoftext|>"], num_workers=1)
    parallel = pretokenize_file(str(sample), ["<|endoftext|>"], num_workers=4)
    assert serial == parallel
