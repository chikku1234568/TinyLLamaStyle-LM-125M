"""Export trained BPE vocab/merges to Hugging Face `tokenizer.json` and verify parity."""

import argparse
import gzip
import json
import random
import time
from pathlib import Path

from tokenizers import AddedToken, Tokenizer as HFTokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTokenizer

from config import (
    ARTIFACTS_DIR,
    BPE_SAMPLE_PATH,
    DATA_DIR,
    HF_TOKENIZER_PATH,
    MERGES_PATH,
    SEED,
    SPECIAL_TOKENS,
    VOCAB_PATH,
)
from tokenizer.tokenizer import Tokenizer
from tokenizer.train_bpe import load_bpe


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 bijection mapping each byte (0..255) to a printable Unicode character."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _encode_bytes_gpt2(raw: bytes, b2u: dict[int, str]) -> str:
    return "".join(b2u[b] for b in raw)


def export_hf_tokenizer(
    vocab_path: Path = VOCAB_PATH,
    merges_path: Path = MERGES_PATH,
    output_path: Path = HF_TOKENIZER_PATH,
    special_tokens: list[str] = SPECIAL_TOKENS,
) -> HFTokenizer:
    """Build and save an HF `tokenizer.json` matching our byte-level BPE vocab/merges."""
    vocab, merges = load_bpe(vocab_path, merges_path)
    b2u = bytes_to_unicode()
    special_set = set(special_tokens)

    hf_vocab: dict[str, int] = {}
    for idx, tok_bytes in sorted(vocab.items()):
        # Keep special tokens as literal strings; encode byte/merged tokens via GPT-2 table
        try:
            as_str = tok_bytes.decode("utf-8")
        except UnicodeDecodeError:
            as_str = None
        if as_str is not None and as_str in special_set:
            hf_vocab[as_str] = idx
        else:
            hf_vocab[_encode_bytes_gpt2(tok_bytes, b2u)] = idx

    hf_merges: list[tuple[str, str]] = [
        (_encode_bytes_gpt2(left, b2u), _encode_bytes_gpt2(right, b2u))
        for left, right in merges
    ]

    hf_tok = HFTokenizer(BPE(vocab=hf_vocab, merges=hf_merges, byte_fallback=False))
    hf_tok.pre_tokenizer = ByteLevelPreTokenizer(add_prefix_space=False, use_regex=True)
    hf_tok.decoder = ByteLevelDecoder()
    hf_tok.add_special_tokens(
        [
            AddedToken(tok, single_word=False, lstrip=False, rstrip=False, normalized=False, special=True)
            for tok in special_tokens
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    hf_tok.save(str(output_path))
    return hf_tok


def sample_heldout_docs(
    data_dir: Path = DATA_DIR,
    n_docs: int = 1000,
    seed: int = SEED + 1,
) -> list[str]:
    """Sample `n_docs` documents from cleaned shards (using a different seed than BPE sampling)."""
    shards = sorted(data_dir.glob("cleaned_*.jsonl.gz"))
    rng = random.Random(seed)
    chosen_shards = rng.sample(shards, min(len(shards), 10))
    pool: list[str] = []
    per_shard = max(200, (n_docs * 2) // len(chosen_shards))
    for shard in chosen_shards:
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= per_shard * 5:
                    break
                if rng.random() < 0.25:
                    pool.append(json.loads(line)["text"])
    rng.shuffle(pool)
    return pool[:n_docs]


def verify_parity_and_report(
    num_parity_docs: int = 1000,
    train_time_sec: float | None = None,
) -> dict:
    """Verify exact encode/decode parity against HF tokenizer and write tokenizer_report.json."""
    vocab, _ = load_bpe(VOCAB_PATH, MERGES_PATH)
    py_tok = Tokenizer.from_files(VOCAB_PATH, MERGES_PATH, SPECIAL_TOKENS)
    hf_tok = HFTokenizer.from_file(str(HF_TOKENIZER_PATH))

    assert hf_tok.get_vocab_size() == len(vocab) == 32_768

    docs = sample_heldout_docs(n_docs=num_parity_docs)
    mismatches = 0
    for idx, doc in enumerate(docs):
        py_ids = py_tok.encode(doc)
        hf_ids = hf_tok.encode(doc, add_special_tokens=False).ids
        if py_ids != hf_ids:
            mismatches += 1
            if mismatches <= 3:
                print(f"Mismatch on doc {idx}: py len={len(py_ids)} hf len={len(hf_ids)}")
        assert py_tok.decode(py_ids) == doc, f"Python roundtrip failed on doc {idx}"
        assert hf_tok.decode(hf_ids, skip_special_tokens=False) == doc, f"HF roundtrip failed on doc {idx}"

    if mismatches:
        raise AssertionError(f"Found {mismatches}/{len(docs)} parity mismatches vs HF tokenizer!")

    # Special token parity check
    special_sample = "Hello<|endoftext|><|im_start|>user\nhi<|im_end|>"
    assert py_tok.encode(special_sample) == hf_tok.encode(special_sample, add_special_tokens=False).ids

    # Compression ratio on 10 sampled held-out docs (A1 §2.7a)
    sample_10 = docs[:10]
    total_bytes_10 = sum(len(d.encode("utf-8")) for d in sample_10)
    total_tokens_10 = sum(len(py_tok.encode(d)) for d in sample_10)
    compression_ratio = total_bytes_10 / total_tokens_10

    # Throughput benchmark (Python Tokenizer & HF fast Tokenizer)
    bench_docs = docs[:200]
    bench_bytes = sum(len(d.encode("utf-8")) for d in bench_docs)

    t0 = time.perf_counter()
    for d in bench_docs:
        py_tok.encode(d)
    py_dt = time.perf_counter() - t0

    t0 = time.perf_counter()
    hf_tok.encode_batch(bench_docs, add_special_tokens=False)
    hf_dt = time.perf_counter() - t0

    full_corpus_bytes = 10_000_007_009  # fallback; overridden if report exists
    cleanup_report_path = DATA_DIR / "data_cleanup_report.json"
    if cleanup_report_path.exists():
        cleanup_report = json.loads(cleanup_report_path.read_text(encoding="utf-8"))
        full_corpus_bytes = cleanup_report["stats"]["kept_chars"]

    longest_20 = [
        tok.decode("utf-8", errors="replace")
        for tok in sorted(vocab.values(), key=len, reverse=True)[:20]
    ]

    report = {
        "vocab_size": len(vocab),
        "training_sample_bytes": BPE_SAMPLE_PATH.stat().st_size if BPE_SAMPLE_PATH.exists() else None,
        "training_time_sec": train_time_sec,
        "parity_docs_checked": len(docs),
        "parity_mismatches": mismatches,
        "compression_bytes_per_token_10docs": round(compression_ratio, 4),
        "longest_20_tokens": longest_20,
        "py_throughput_bytes_per_sec": round(bench_bytes / py_dt, 1),
        "hf_throughput_bytes_per_sec": round(bench_bytes / hf_dt, 1),
        "est_full_corpus_encode_sec_py": round(full_corpus_bytes / (bench_bytes / py_dt), 1),
        "est_full_corpus_encode_sec_hf_single_proc": round(full_corpus_bytes / (bench_bytes / hf_dt), 1),
    }

    report_path = ARTIFACTS_DIR / "tokenizer_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export HF tokenizer.json, verify parity, write report.")
    parser.add_argument("--parity-docs", type=int, default=1000)
    parser.add_argument("--train-time-sec", type=float, default=66.2)
    args = parser.parse_args()

    export_hf_tokenizer()
    report = verify_parity_and_report(
        num_parity_docs=args.parity_docs,
        train_time_sec=args.train_time_sec,
    )
    print(json.dumps(report, indent=2))
