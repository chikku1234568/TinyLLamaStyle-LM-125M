"""Plot pretraining, evaluation, and serving telemetry into PNG dashboards."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_training_log(log_path: Path, output_path: Path) -> Path:
    train_steps, train_toks, train_loss, grad_norms, lrs, mfu = [], [], [], [], [], []
    val_steps, val_toks, val_loss, val_ppl = [], [], [], []

    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "train_loss" in row:
            train_steps.append(row["step"])
            train_toks.append(row["tokens_seen"] / 1e9)
            train_loss.append(row["train_loss"])
            grad_norms.append(row.get("grad_norm", 0.0))
            lrs.append(row["lr"])
            mfu.append(row.get("mfu_pct", 0.0))
        if "val_loss" in row:
            val_steps.append(row["step"])
            val_toks.append(row.get("tokens_seen", row["step"]) / 1e9)
            val_loss.append(row["val_loss"])
            val_ppl.append(row["ppl"])

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    fig.suptitle("TinyLlama 125M Pretraining Telemetry", fontsize=14, fontweight="bold")

    # 1. Train & Val Loss
    ax = axes[0, 0]
    ax.plot(train_toks, train_loss, label="Train loss", alpha=0.8)
    if val_loss:
        ax.plot(val_toks, val_loss, "o-", label="Val loss", linewidth=2, markersize=4)
    ax.set_xlabel("Tokens seen (B)")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Loss vs. Tokens")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # 2. Validation Perplexity
    ax = axes[0, 1]
    if val_ppl:
        ax.plot(val_steps, val_ppl, "o-", color="tab:orange", linewidth=2, markersize=4)
        ax.set_yscale("log")
    ax.set_xlabel("Step")
    ax.set_ylabel("Perplexity (log scale)")
    ax.set_title("Validation Perplexity")
    ax.grid(True, alpha=0.3)

    # 3. Learning Rate & Grad Norm
    ax = axes[1, 0]
    ax.plot(train_steps, lrs, color="tab:green", label="LR")
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning rate", color="tab:green")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(train_steps, grad_norms, color="tab:red", alpha=0.5, label="Grad norm")
    ax2.set_ylabel("Grad norm", color="tab:red")
    ax.set_title("LR Schedule (WSD) & Grad Norm")

    # 4. MFU (%)
    ax = axes[1, 1]
    ax.plot(train_steps, mfu, color="tab:purple")
    ax.set_xlabel("Step")
    ax.set_ylabel("MFU (% of 989 TFLOPS)")
    ax.set_title("H100 MFU")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_eval_dashboard(
    eval_base_path: Path,
    eval_sft_path: Path,
    eval_dpo_path: Path,
    eval_post_path: Path,
    output_path: Path,
) -> Path:
    """Plot Base -> SFT -> DPO perplexity, instruction following, and knowledge benchmarks."""
    base_e = json.loads(eval_base_path.read_text(encoding="utf-8"))
    sft_e = json.loads(eval_sft_path.read_text(encoding="utf-8"))
    dpo_e = json.loads(eval_dpo_path.read_text(encoding="utf-8"))
    post = json.loads(eval_post_path.read_text(encoding="utf-8"))["stages"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    fig.suptitle("TinyLlama 125M Evaluation Progression: Base -> SFT -> DPO", fontsize=13, fontweight="bold")
    stages = ["Base", "SFT", "DPO"]
    colors = ["#4c72b0", "#dd8452", "#55a868"]

    # 1. Perplexity: Chat Assistant vs. Pretrain Corpus
    ax = axes[0]
    x = np.arange(3)
    w = 0.36
    chat_ppls = [post["base"]["chat_assistant_val_ppl"], post["sft"]["chat_assistant_val_ppl"], post["dpo"]["chat_assistant_val_ppl"]]
    fw_ppls = [base_e["val_ppl"], sft_e["val_ppl"], dpo_e["val_ppl"]]
    b1 = ax.bar(x - w / 2, chat_ppls, w, label="smol-smoltalk Chat PPL", color="#55a868")
    b2 = ax.bar(x + w / 2, fw_ppls, w, label="FineWeb-Edu Val PPL", color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Perplexity (lower is better)")
    ax.set_title("Chat Fluency vs. Pretrain Perplexity")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.5, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    # 2. IFEval Verifiable Instruction Following
    ax = axes[1]
    metrics_if = [
        ("Prompt\nStrict", "ifeval_prompt_strict"),
        ("Inst\nStrict", "ifeval_inst_strict"),
        ("Prompt\nLoose", "ifeval_prompt_loose"),
        ("Inst\nLoose", "ifeval_inst_loose"),
    ]
    x_if = np.arange(len(metrics_if))
    w_if = 0.25
    for idx, (st_key, st_lbl) in enumerate([("base", "Base"), ("sft", "SFT"), ("dpo", "DPO")]):
        vals = [post[st_key][k] * 100.0 for _, k in metrics_if]
        bars = ax.bar(x_if + (idx - 1) * w_if, vals, w_if, label=st_lbl, color=colors[idx])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.1f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x_if)
    ax.set_xticklabels([m[0] for m in metrics_if])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 32)
    ax.set_title("IFEval Instruction Following (541 prompts)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    # 3. Knowledge & Reasoning Benchmarks
    ax = axes[2]
    benches = [
        ("PIQA", lambda st, e: e["benchmarks"]["piqa"]["acc,none"] * 100.0),
        ("ARC-Easy", lambda st, e: e["benchmarks"]["arc_easy"]["acc,none"] * 100.0),
        ("TruthfulQA\nMC2", lambda st, e: post[st]["truthfulqa_mc2_acc"] * 100.0),
        ("HellaSwag\n(norm)", lambda st, e: e["benchmarks"]["hellaswag"]["acc_norm,none"] * 100.0),
    ]
    x_b = np.arange(len(benches))
    stage_objs = [("base", "Base", base_e), ("sft", "SFT", sft_e), ("dpo", "DPO", dpo_e)]
    for idx, (st_key, st_lbl, st_e) in enumerate(stage_objs):
        vals = [fn(st_key, st_e) for _, fn in benches]
        bars = ax.bar(x_b + (idx - 1) * w_if, vals, w_if, label=st_lbl, color=colors[idx])
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x_b)
    ax.set_xticklabels([b[0] for b in benches])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 72)
    ax.set_title("Knowledge & Commonsense (Preserved)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_serving_dashboard(
    vllm_path: Path,
    local_path: Path,
    output_path: Path,
) -> Path:
    """Plot vLLM (RTX 4090) vs. Ollama (RTX 3060 / CPU) throughput and TTFT vs. concurrency."""
    vllm = json.loads(vllm_path.read_text(encoding="utf-8"))["concurrency_sweep"]
    local = json.loads(local_path.read_text(encoding="utf-8"))["modes"]
    ol_gpu = local["ollama_rtx3060"]["concurrency_sweep"]
    ol_cpu = local["ollama_cpu"]["concurrency_sweep"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle("TinyLlama 125M Serving Benchmarks: Cloud vLLM vs. Local Ollama (DPO Model)", fontsize=13, fontweight="bold")

    # 1. Total Output Throughput vs. Concurrency
    ax = axes[0]
    ax.plot([r["concurrency"] for r in vllm], [r["throughput_tok_per_sec"] for r in vllm], "o-", linewidth=2.2, label="vLLM (RTX 4090, bf16)", color="#55a868")
    ax.plot([r["concurrency"] for r in ol_gpu], [r["throughput_tok_per_sec"] for r in ol_gpu], "s--", linewidth=2, label="Ollama (RTX 3060 Laptop, F16)", color="#4c72b0")
    ax.plot([r["concurrency"] for r in ol_cpu], [r["throughput_tok_per_sec"] for r in ol_cpu], "^:", linewidth=2, label="Ollama (Ryzen 9 5900HX CPU, F16)", color="#dd8452")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("Total Throughput (tok/s, log scale)")
    ax.set_title("Throughput Scaling vs. Concurrency")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.annotate(f"{vllm[-1]['throughput_tok_per_sec']:,.0f} tok/s", xy=(vllm[-1]["concurrency"], vllm[-1]["throughput_tok_per_sec"]), xytext=(-45, -18), textcoords="offset points", fontsize=8, fontweight="bold", color="#2f6f3e")

    # 2. TTFT p50 vs. Concurrency
    ax = axes[1]
    ax.plot([r["concurrency"] for r in vllm], [r["ttft_ms_p50"] for r in vllm], "o-", linewidth=2.2, label="vLLM (RTX 4090)", color="#55a868")
    ax.plot([r["concurrency"] for r in ol_gpu], [r["ttft_ms_p50"] for r in ol_gpu], "s--", linewidth=2, label="Ollama (RTX 3060 Laptop)", color="#4c72b0")
    ax.plot([r["concurrency"] for r in ol_cpu], [r["ttft_ms_p50"] for r in ol_cpu], "^:", linewidth=2, label="Ollama (Ryzen 9 CPU)", color="#dd8452")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks([1, 4, 8, 16, 32, 64])
    ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax.set_xlabel("Concurrency")
    ax.set_ylabel("TTFT p50 (ms, log scale)")
    ax.set_title("Time To First Token (p50) vs. Concurrency")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    ax.annotate(f"{vllm[-1]['ttft_ms_p50']:.1f} ms @ c=64", xy=(vllm[-1]["concurrency"], vllm[-1]["ttft_ms_p50"]), xytext=(-70, 10), textcoords="offset points", fontsize=8, fontweight="bold", color="#2f6f3e")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot pretraining, eval, and serving dashboards.")
    parser.add_argument("--log", type=Path, default=Path("artifacts/checkpoints/train_log.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/checkpoints/training_dashboard.png"))
    parser.add_argument("--all-dashboards", action="store_true", help="Generate eval_dashboard.png and serving_dashboard.png.")
    args = parser.parse_args()
    if args.all_dashboards:
        e_out = plot_eval_dashboard(
            Path("artifacts/eval_base.json"),
            Path("artifacts/eval_sft.json"),
            Path("artifacts/eval_dpo.json"),
            Path("artifacts/eval_post.json"),
            Path("artifacts/eval_dashboard.png"),
        )
        s_out = plot_serving_dashboard(
            Path("artifacts/bench_vllm.json"),
            Path("artifacts/bench_local.json"),
            Path("artifacts/serving_dashboard.png"),
        )
        print(f"Saved {e_out} and {s_out}")
    else:
        out = plot_training_log(args.log, args.out)
        print(f"Saved plot to {out}")
