"""Evaluate a Hugging Face LlamaForCausalLM export on val_000.bin (val loss / PPL) and lm-eval benchmarks."""

import argparse
import json
import math
from pathlib import Path

import lm_eval
from lm_eval.models.huggingface import HFLM
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaForCausalLM

from config import ARTIFACTS_DIR, CONTEXT_LENGTH, SHARDS_DIR
from data.loader import load_shard


@torch.inference_mode()
def eval_val_perplexity(
    model_dir: Path,
    shards_dir: Path,
    device: str,
    dtype: torch.dtype,
    num_seqs: int = 256,
    context_length: int = CONTEXT_LENGTH,
    batch_size: int = 8,
) -> dict:
    """Measure deterministic validation cross-entropy loss and perplexity on val_000.bin."""
    val_shard = load_shard(shards_dir / "val_000.bin")
    model = LlamaForCausalLM.from_pretrained(model_dir, dtype=dtype).to(device).eval()

    stride = context_length
    max_seqs = min(num_seqs, (len(val_shard) - 1) // stride)
    losses: list[float] = []

    for start_idx in range(0, max_seqs, batch_size):
        end_idx = min(max_seqs, start_idx + batch_size)
        seqs = np.stack(
            [
                val_shard[k * stride : k * stride + context_length + 1].astype(np.int64)
                for k in range(start_idx, end_idx)
            ]
        )
        t = torch.from_numpy(seqs).to(device)
        x, y = t[:, :-1], t[:, 1:]
        logits = model(x).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1))
        losses.append(float(loss.item()) * x.size(0))

    mean_loss = sum(losses) / max_seqs
    ppl = math.exp(min(mean_loss, 20.0))
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return {
        "val_tokens_evaluated": max_seqs * context_length,
        "val_loss": round(mean_loss, 4),
        "val_ppl": round(ppl, 2),
    }


def run_eval(
    model_dir: Path,
    shards_dir: Path,
    out_path: Path,
    tasks: list[str],
    batch_size: str | int = "auto",
    limit: int | None = None,
) -> dict:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    dtype_str = "float16" if device.startswith("cuda") else "float32"

    # Verify tokenizer + model load cleanly (use_kernels=False avoids Linux-only triton/liger-kernels on Windows)
    tok = AutoTokenizer.from_pretrained(model_dir)
    val_metrics = eval_val_perplexity(model_dir, shards_dir, device=device, dtype=dtype)

    model = LlamaForCausalLM.from_pretrained(model_dir, dtype=dtype, use_kernels=False).to(device).eval()
    hflm = HFLM(pretrained=model, tokenizer=tok, batch_size=batch_size, max_length=CONTEXT_LENGTH)
    lm_results = lm_eval.simple_evaluate(
        model=hflm,
        tasks=tasks,
        num_fewshot=0,
        batch_size=batch_size,
        limit=limit,
    )

    bench_summary = {}
    for task_name, metrics in lm_results["results"].items():
        bench_summary[task_name] = {
            k: round(float(v), 4) if isinstance(v, (int, float)) else v
            for k, v in metrics.items()
            if k.startswith(("acc,", "acc_norm,"))
        }

    report = {
        "model_dir": str(model_dir),
        "device": device,
        "dtype": dtype_str,
        **val_metrics,
        "benchmarks": bench_summary,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run val PPL + lm-eval benchmarks.")
    parser.add_argument("--model-dir", type=Path, default=ARTIFACTS_DIR / "hf_export")
    parser.add_argument("--shards-dir", type=Path, default=SHARDS_DIR)
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "eval_base.json")
    parser.add_argument("--tasks", nargs="+", default=["hellaswag", "arc_easy", "piqa"])
    parser.add_argument("--batch-size", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    bs: str | int = int(args.batch_size) if str(args.batch_size).isdigit() else args.batch_size
    report = run_eval(
        model_dir=args.model_dir,
        shards_dir=args.shards_dir,
        out_path=args.out,
        tasks=args.tasks,
        batch_size=bs,
        limit=args.limit,
    )
    print(json.dumps(report, indent=2))
