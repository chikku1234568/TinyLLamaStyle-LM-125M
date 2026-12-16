"""Plot pretraining telemetry from train_log.jsonl into a 4-panel dashboard PNG."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot train_log.jsonl telemetry.")
    parser.add_argument("--log", type=Path, default=Path("artifacts/checkpoints/train_log.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/checkpoints/training_dashboard.png"))
    args = parser.parse_args()
    out = plot_training_log(args.log, args.out)
    print(f"Saved plot to {out}")
