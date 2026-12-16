"""Encode cleaned FineWeb-Edu documents into uint16 binary shards using parity-verified HF tokenizer."""

import argparse
import array
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

# Disable Rust Rayon thread pools inside worker processes before importing tokenizers.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
from tokenizers import Tokenizer as HFTokenizer

from config import (
    DATA_DIR,
    EOT_TOKEN,
    HF_TOKENIZER_PATH,
    SEED,
    SHARD_TOKENS,
    SHARDS_DIR,
    VAL_TARGET_TOKENS,
    VOCAB_SIZE,
)

_WORKER_TOK: HFTokenizer | None = None
_WORKER_EOT_ID: int = 256
_WORKER_VAL_PROB: float = 0.00422
_WORKER_SEED: int = SEED
_WORKER_PARTS_DIR: Path | None = None


def _init_worker(
    hf_tok_path: str,
    eot_id: int,
    val_prob: float,
    seed: int,
    parts_dir: str,
) -> None:
    global _WORKER_TOK, _WORKER_EOT_ID, _WORKER_VAL_PROB, _WORKER_SEED, _WORKER_PARTS_DIR
    _WORKER_TOK = HFTokenizer.from_file(hf_tok_path)
    _WORKER_EOT_ID = eot_id
    _WORKER_VAL_PROB = val_prob
    _WORKER_SEED = seed
    _WORKER_PARTS_DIR = Path(parts_dir)


def _is_val_doc(doc_id: str, seed: int, val_prob: float) -> bool:
    digest = hashlib.blake2b(f"{seed}:{doc_id}".encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "big") / (1 << 64)) < val_prob


def _encode_group_to_file(texts: list[str], out_path: Path, eot_id: int) -> int:
    assert _WORKER_TOK is not None
    if not texts:
        out_path.write_bytes(b"")
        return 0

    buf = array.array("H")
    batch_size = 2048
    for start in range(0, len(texts), batch_size):
        encs = _WORKER_TOK.encode_batch(texts[start : start + batch_size], add_special_tokens=False)
        for enc in encs:
            ids = enc.ids
            if ids and max(ids) >= VOCAB_SIZE:
                raise ValueError(f"Token id {max(ids)} >= VOCAB_SIZE {VOCAB_SIZE}")
            buf.extend(ids)
            buf.append(eot_id)

    tmp_path = out_path.with_suffix(".bin.tmp")
    with open(tmp_path, "wb") as fh:
        buf.tofile(fh)
    tmp_path.replace(out_path)
    return len(buf)


def _encode_input_shard(args: tuple[int, str]) -> dict:
    idx, shard_path_str = args
    assert _WORKER_PARTS_DIR is not None

    meta_part = _WORKER_PARTS_DIR / f"part_{idx:04d}.json"
    train_part = _WORKER_PARTS_DIR / f"part_{idx:04d}_train.bin"
    val_part = _WORKER_PARTS_DIR / f"part_{idx:04d}_val.bin"
    digest_part = _WORKER_PARTS_DIR / f"part_{idx:04d}_digests.bin"

    if meta_part.exists() and train_part.exists() and val_part.exists() and digest_part.exists():
        info = json.loads(meta_part.read_text(encoding="utf-8"))
        info["train_part"] = str(train_part)
        info["val_part"] = str(val_part)
        info["digest_part"] = str(digest_part)
        return info

    train_texts: list[str] = []
    val_texts: list[str] = []
    val_doc_ids: list[str] = []
    digests_buf = bytearray()
    total_bytes = 0

    with gzip.open(shard_path_str, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            doc_id = obj["id"]
            text = obj["text"]
            total_bytes += len(text.encode("utf-8"))
            digests_buf.extend(hashlib.blake2b(doc_id.encode("utf-8"), digest_size=8).digest())
            if _is_val_doc(doc_id, _WORKER_SEED, _WORKER_VAL_PROB):
                val_texts.append(text)
                val_doc_ids.append(doc_id)
            else:
                train_texts.append(text)

    train_tokens = _encode_group_to_file(train_texts, train_part, _WORKER_EOT_ID)
    val_tokens = _encode_group_to_file(val_texts, val_part, _WORKER_EOT_ID)
    digest_part.write_bytes(bytes(digests_buf))

    info = {
        "idx": idx,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_docs": len(train_texts),
        "val_docs": len(val_texts),
        "val_doc_ids": val_doc_ids,
        "total_bytes": total_bytes,
    }
    meta_part.write_text(json.dumps(info), encoding="utf-8")
    info["train_part"] = str(train_part)
    info["val_part"] = str(val_part)
    info["digest_part"] = str(digest_part)
    return info


class _ShardWriter:
    """Streams uint16 part files into fixed-size shards via atomic .tmp -> .bin renames."""

    def __init__(self, out_dir: Path, prefix: str, shard_tokens: int) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.shard_tokens = shard_tokens
        self.shard_idx = 0
        self.tokens_in_current = 0
        self.total_tokens = 0
        self.shard_counts: dict[str, int] = {}
        self._tmp_path: Path | None = None
        self._fh = None

    def _open_next(self) -> None:
        name = f"{self.prefix}_{self.shard_idx:03d}.bin"
        self._tmp_path = self.out_dir / f"{name}.tmp"
        self._fh = open(self._tmp_path, "wb")
        self.tokens_in_current = 0

    def _close_current(self) -> None:
        if self._fh is None or self._tmp_path is None:
            return
        self._fh.close()
        self._fh = None
        final_name = f"{self.prefix}_{self.shard_idx:03d}.bin"
        self._tmp_path.replace(self.out_dir / final_name)
        self.shard_counts[final_name] = self.tokens_in_current
        self._tmp_path = None
        self.shard_idx += 1
        self.tokens_in_current = 0

    def write_file(self, part_path: Path) -> None:
        size_bytes = part_path.stat().st_size
        if size_bytes == 0:
            return
        with open(part_path, "rb") as src:
            remaining_tokens = size_bytes // 2
            while remaining_tokens > 0:
                if self._fh is None:
                    self._open_next()
                space = self.shard_tokens - self.tokens_in_current
                take = min(space, remaining_tokens)
                # Stream in <=16 MB chunks to keep RAM tiny
                to_copy = take * 2
                while to_copy > 0:
                    chunk = src.read(min(to_copy, 16 * 1024 * 1024))
                    self._fh.write(chunk)
                    to_copy -= len(chunk)
                self.tokens_in_current += take
                self.total_tokens += take
                remaining_tokens -= take
                if self.tokens_in_current >= self.shard_tokens:
                    self._close_current()

    def finish(self) -> None:
        if self._fh is not None and self.tokens_in_current > 0:
            self._close_current()


def _estimate_val_prob(data_dir: Path, hf_tok_path: Path, val_target_tokens: int) -> float:
    report_path = data_dir / "data_cleanup_report.json"
    if not report_path.exists():
        return val_target_tokens / 2_400_000_000
    report = json.loads(report_path.read_text(encoding="utf-8"))
    kept_chars = report["stats"]["kept_chars"]
    kept_docs = report["stats"]["kept_docs"]
    tok_report_path = hf_tok_path.parent / "tokenizer_report.json"
    bpt = 4.22
    if tok_report_path.exists():
        tok_rep = json.loads(tok_report_path.read_text(encoding="utf-8"))
        bpt = tok_rep.get("compression_bytes_per_token_10docs", bpt)
    est_total_tokens = (kept_chars / bpt) + kept_docs
    return min(0.5, val_target_tokens / est_total_tokens)


def build_shards(
    data_dir: Path = DATA_DIR,
    hf_tok_path: Path = HF_TOKENIZER_PATH,
    shards_dir: Path = SHARDS_DIR,
    shard_tokens: int = SHARD_TOKENS,
    val_target_tokens: int = VAL_TARGET_TOKENS,
    seed: int = SEED,
    num_workers: int | None = None,
) -> dict:
    input_shards = sorted(data_dir.glob("cleaned_*.jsonl.gz"))
    if not input_shards:
        raise FileNotFoundError(f"No cleaned_*.jsonl.gz found in {data_dir}")

    hf_tok = HFTokenizer.from_file(str(hf_tok_path))
    eot_id = hf_tok.token_to_id(EOT_TOKEN)
    if eot_id is None:
        raise ValueError(f"{EOT_TOKEN} not found in {hf_tok_path}")

    tok_sha256 = hashlib.sha256(hf_tok_path.read_bytes()).hexdigest()
    val_prob = _estimate_val_prob(data_dir, hf_tok_path, val_target_tokens)

    shards_dir.mkdir(parents=True, exist_ok=True)
    parts_dir = shards_dir / "_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    for old_out in shards_dir.glob("*.bin*"):
        old_out.unlink()

    workers = num_workers or min(8, max(1, (os.cpu_count() or 4) // 2))
    t0 = time.perf_counter()

    results_by_idx: dict[int, dict] = {}
    tasks = [(idx, str(p)) for idx, p in enumerate(input_shards)]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(hf_tok_path), eot_id, val_prob, seed, str(parts_dir)),
    ) as ex:
        futures = [ex.submit(_encode_input_shard, t) for t in tasks]
        done_count = 0
        for fut in as_completed(futures):
            res = fut.result()
            results_by_idx[res["idx"]] = res
            done_count += 1
            if done_count % 5 == 0 or done_count == len(tasks):
                elapsed = time.perf_counter() - t0
                print(f"Encoded {done_count}/{len(tasks)} input shards ({elapsed:.1f}s)", flush=True)

    train_writer = _ShardWriter(shards_dir, "train", shard_tokens)
    val_writer = _ShardWriter(shards_dir, "val", shard_tokens)
    val_doc_ids: list[str] = []
    seen_digests: set[bytes] = set()
    train_docs = 0
    val_docs = 0
    total_bytes = 0

    for idx in range(len(input_shards)):
        res = results_by_idx[idx]
        raw_digests = Path(res["digest_part"]).read_bytes()
        for off in range(0, len(raw_digests), 8):
            d = raw_digests[off : off + 8]
            if d in seen_digests:
                raise AssertionError("Duplicate document id digest detected across shards!")
            seen_digests.add(d)

        train_writer.write_file(Path(res["train_part"]))
        val_writer.write_file(Path(res["val_part"]))
        train_docs += res["train_docs"]
        val_docs += res["val_docs"]
        val_doc_ids.extend(res["val_doc_ids"])
        total_bytes += res["total_bytes"]

        # Remove consumed temp files immediately
        for key in ("train_part", "val_part", "digest_part"):
            Path(res[key]).unlink(missing_ok=True)
        (parts_dir / f"part_{idx:04d}.json").unlink(missing_ok=True)

    parts_dir.rmdir()
    train_writer.finish()
    val_writer.finish()

    val_ids_path = shards_dir / "val_doc_ids.json"
    val_ids_path.write_text(json.dumps(val_doc_ids), encoding="utf-8")

    all_shards = {**train_writer.shard_counts, **val_writer.shard_counts}
    total_tokens = train_writer.total_tokens + val_writer.total_tokens
    total_disk_bytes = sum((shards_dir / name).stat().st_size for name in all_shards)

    meta = {
        "tokenizer_sha256": tok_sha256,
        "vocab_size": VOCAB_SIZE,
        "dtype": "uint16",
        "eot_token": EOT_TOKEN,
        "eot_token_id": eot_id,
        "seed": seed,
        "val_prob": round(val_prob, 6),
        "shard_tokens_target": shard_tokens,
        "train_tokens": train_writer.total_tokens,
        "val_tokens": val_writer.total_tokens,
        "total_tokens": total_tokens,
        "train_docs": train_docs,
        "val_docs": val_docs,
        "total_docs": train_docs + val_docs,
        "total_corpus_bytes": total_bytes,
        "corpus_bytes_per_token": round(total_bytes / total_tokens, 4),
        "num_train_shards": len(train_writer.shard_counts),
        "num_val_shards": len(val_writer.shard_counts),
        "total_disk_bytes": total_disk_bytes,
        "shards": all_shards,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }

    meta_path = shards_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Encode corpus into uint16 train/val shards.")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    meta = build_shards(num_workers=args.workers)
    print(json.dumps({k: v for k, v in meta.items() if k != "shards"}, indent=2))
