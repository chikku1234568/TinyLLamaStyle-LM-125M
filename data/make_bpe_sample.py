"""Build a reproducible text sample across all cleaned FineWeb-Edu shards for BPE training."""

import argparse
import gzip
import json
import random
from pathlib import Path

from config import BPE_SAMPLE_PATH, BPE_SAMPLE_TARGET_MB, DATA_DIR, EOT_TOKEN, SEED


def make_bpe_sample(
    data_dir: Path = DATA_DIR,
    output_path: Path = BPE_SAMPLE_PATH,
    target_mb: int = BPE_SAMPLE_TARGET_MB,
    seed: int = SEED,
) -> dict:
    """Reservoir-sample documents across all cleaned shards until ~target_mb UTF-8 bytes."""
    shards = sorted(data_dir.glob("cleaned_*.jsonl.gz"))
    if not shards:
        raise FileNotFoundError(f"No cleaned_*.jsonl.gz files found in {data_dir}")

    report_path = data_dir / "data_cleanup_report.json"
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        total_docs = report["stats"]["kept_docs"]
        total_chars = report["stats"]["kept_chars"]
        avg_bytes_per_doc = total_chars / total_docs
    else:
        total_docs = None
        avg_bytes_per_doc = 4800.0

    target_bytes = target_mb * 1024 * 1024
    # Oversample slightly (1.15x) so we cleanly hit target_bytes across all shards
    est_needed_docs = int((target_bytes / avg_bytes_per_doc) * 1.15)
    if total_docs:
        sample_prob = min(1.0, est_needed_docs / total_docs)
    else:
        sample_prob = 0.03

    rng = random.Random(seed)
    sampled_docs: list[str] = []
    for shard in shards:
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            for line in f:
                if rng.random() < sample_prob:
                    doc = json.loads(line)["text"]
                    sampled_docs.append(doc)

    rng.shuffle(sampled_docs)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".tmp")
    eot_bytes = EOT_TOKEN.encode("utf-8")
    written_bytes = 0
    written_docs = 0

    with open(tmp_path, "wb") as out:
        for doc in sampled_docs:
            encoded = doc.encode("utf-8")
            if written_docs > 0:
                out.write(eot_bytes)
                written_bytes += len(eot_bytes)
            out.write(encoded)
            written_bytes += len(encoded)
            written_docs += 1
            if written_bytes >= target_bytes:
                break

    tmp_path.replace(output_path)
    return {
        "output_path": str(output_path),
        "docs": written_docs,
        "bytes": written_bytes,
        "mb": round(written_bytes / (1024 * 1024), 2),
        "seed": seed,
        "shards_scanned": len(shards),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create BPE training text sample.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=BPE_SAMPLE_PATH)
    parser.add_argument("--target-mb", type=int, default=BPE_SAMPLE_TARGET_MB)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    stats = make_bpe_sample(
        data_dir=args.data_dir,
        output_path=args.output,
        target_mb=args.target_mb,
        seed=args.seed,
    )
    print(json.dumps(stats, indent=2))
