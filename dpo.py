"""Direct Preference Optimization (Component 8b) on HuggingFaceH4/ultrafeedback_binarized.

Loads the SFT HF LlamaForCausalLM export, filters preference pairs fitting inside
max_seq_len=1024, precomputes exact reference-model log-probabilities once under
torch.inference_mode(), trains the policy with full-parameter DPO (AdamW + cosine LR
under bf16 autocast with fp32 master weights), logs preference accuracy/margins + PNG
dashboard, and exports the aligned HF chat model.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
import random
import time
from pathlib import Path

from datasets import load_dataset
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, GenerationConfig, LlamaForCausalLM

from config import ARTIFACTS_DIR, CONTEXT_LENGTH, EOT_TOKEN
from sft import CHATML_TEMPLATE, format_and_tokenize_chat, run_chat_samples


@dataclass
class DPOConfig:
    model_dir: Path = ARTIFACTS_DIR / "hf_sft"
    out_dir: Path = ARTIFACTS_DIR / "dpo"
    hf_out_dir: Path = ARTIFACTS_DIR / "hf_dpo"
    dataset_name: str = "HuggingFaceH4/ultrafeedback_binarized"
    max_examples: int | None = None  # None -> all train_prefs pairs fitting <= max_seq_len
    val_examples: int = 1_000
    epochs: int = 1
    max_seq_len: int = CONTEXT_LENGTH
    global_batch_seqs: int = 64
    micro_batch_size: int = 4  # 4 pairs = up to 8 sequences concatenated per forward pass
    ref_batch_size: int = 16
    beta: float = 0.1
    peak_lr: float = 5e-6
    min_lr_ratio: float = 0.1
    warmup_frac: float = 0.10
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 100
    save_interval: int = 400
    seed: int = 42


def _render_length(messages: list[dict], tok) -> int:
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    return len(tok.encode(text, add_special_tokens=False))


def prepare_dpo_pairs(
    dataset_name: str,
    split: str,
    tok,
    max_seq_len: int,
    max_examples: int | None,
    seed: int,
) -> list[dict]:
    """Load preference pairs, dropping truncated pairs so chosen/rejected stay intact."""
    if max_examples is not None and max_examples <= 100:
        ds = load_dataset(dataset_name, split=split, streaming=True).take(max_examples * 3)
    else:
        ds = load_dataset(dataset_name, split=split)
        if max_examples is not None and len(ds) > max_examples * 2:
            ds = ds.shuffle(seed=seed).select(range(max_examples * 2))

    pairs: list[dict] = []
    for row in ds:
        chosen_msgs = row["chosen"]
        rejected_msgs = row["rejected"]
        # Drop pairs exceeding context window so DPO never learns truncation bias.
        if _render_length(chosen_msgs, tok) > max_seq_len or _render_length(rejected_msgs, tok) > max_seq_len:
            continue
        chosen = format_and_tokenize_chat(chosen_msgs, tok, max_seq_len=max_seq_len)
        rejected = format_and_tokenize_chat(rejected_msgs, tok, max_seq_len=max_seq_len)
        if chosen is None or rejected is None:
            continue
        pairs.append(
            {
                "chosen_ids": chosen["input_ids"],
                "chosen_labels": chosen["labels"],
                "rejected_ids": rejected["input_ids"],
                "rejected_labels": rejected["labels"],
                "ref_chosen_logp": 0.0,
                "ref_rejected_logp": 0.0,
            }
        )
        if max_examples is not None and len(pairs) >= max_examples:
            break
    return pairs


def collate_sequences(
    items: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    max_seq_len: int,
    pad_to_multiple_of: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad variable-length `(input_ids, labels)` sequences into a single batch."""
    max_len = max(len(ids) for ids, _ in items)
    if pad_to_multiple_of > 1:
        max_len = min(
            max_seq_len,
            ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of,
        )

    bs = len(items)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)

    for i, (ids, lbls) in enumerate(items):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        labels[i, :n] = torch.tensor(lbls, dtype=torch.long)
        attention_mask[i, :n] = 1

    return input_ids, labels, attention_mask


def compute_sequence_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Return total log P(response | prompt) per sequence in fp32, ignoring -100 tokens."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    bs = logits.size(0)
    keep = shift_labels != -100
    seq_logps = torch.zeros(bs, dtype=torch.float32, device=logits.device)
    if not bool(keep.any()):
        return seq_logps + logits.sum() * 0.0

    selected_logits = shift_logits[keep].float()
    selected_targets = shift_labels[keep]
    token_logps = -F.cross_entropy(selected_logits, selected_targets, reduction="none")
    seq_idx = torch.arange(bs, device=logits.device).unsqueeze(1).expand_as(shift_labels)[keep]
    seq_logps = seq_logps.scatter_add(0, seq_idx, token_logps)
    return seq_logps


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute canonical DPO loss and implicit reward tensors."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    logits_diff = chosen_rewards - rejected_rewards
    losses = -F.logsigmoid(logits_diff)
    return losses.mean(), chosen_rewards.detach(), rejected_rewards.detach()


@torch.inference_mode()
def precompute_ref_logprobs(
    model: LlamaForCausalLM,
    pairs: list[dict],
    pad_token_id: int,
    max_seq_len: int,
    batch_size: int,
    device: str,
    amp_ctx,
) -> None:
    """Populate `ref_chosen_logp` and `ref_rejected_logp` once under the frozen SFT model."""
    model.eval()
    seqs: list[tuple[list[int], list[int]]] = []
    for p in pairs:
        seqs.append((p["chosen_ids"], p["chosen_labels"]))
        seqs.append((p["rejected_ids"], p["rejected_labels"]))

    all_logps: list[float] = []
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start : start + batch_size]
        input_ids, labels, attention_mask = collate_sequences(
            chunk, pad_token_id=pad_token_id, max_seq_len=max_seq_len
        )
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attention_mask = attention_mask.to(device)
        with amp_ctx:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            logps = compute_sequence_logprobs(logits, labels)
        all_logps.extend(logps.tolist())

    for i, p in enumerate(pairs):
        p["ref_chosen_logp"] = float(all_logps[2 * i])
        p["ref_rejected_logp"] = float(all_logps[2 * i + 1])


def make_dpo_batches(
    pairs: list[dict],
    micro_batch_size: int,
    rng: random.Random,
    bucket_size: int = 512,
) -> list[list[dict]]:
    """Shuffle pairs and group similarly sized pairs to minimize padding overhead."""
    order = list(range(len(pairs)))
    rng.shuffle(order)

    batches: list[list[dict]] = []
    for start in range(0, len(order), bucket_size):
        chunk = order[start : start + bucket_size]
        chunk.sort(key=lambda idx: max(len(pairs[idx]["chosen_ids"]), len(pairs[idx]["rejected_ids"])))
        for b_start in range(0, len(chunk), micro_batch_size):
            b_idxs = chunk[b_start : b_start + micro_batch_size]
            if len(b_idxs) == micro_batch_size or len(pairs) < micro_batch_size:
                batches.append([pairs[idx] for idx in b_idxs])

    rng.shuffle(batches)
    return batches


def get_dpo_lr(step: int, total_steps: int, cfg: DPOConfig) -> float:
    warmup_steps = max(1, int(total_steps * cfg.warmup_frac)) if total_steps > 1 else 0
    min_lr = cfg.peak_lr * cfg.min_lr_ratio
    if warmup_steps > 0 and step < warmup_steps:
        return cfg.peak_lr * (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr
    denom = max(1, total_steps - warmup_steps)
    progress = min(1.0, (step + 1 - warmup_steps) / denom)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (cfg.peak_lr - min_lr)


def build_optimizer(model: torch.nn.Module, cfg: DPOConfig) -> torch.optim.AdamW:
    params = [p for p in model.parameters() if p.requires_grad]
    decay_params = [p for p in params if p.ndim >= 2]
    nodecay_params = [p for p in params if p.ndim < 2]
    use_fused = torch.cuda.is_available() and any(p.is_cuda for p in params)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": cfg.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=cfg.peak_lr,
        betas=(cfg.beta1, cfg.beta2),
        fused=use_fused,
    )


def _forward_pair_batch(
    model: torch.nn.Module,
    batch: list[dict],
    pad_token_id: int,
    cfg: DPOConfig,
    device: str,
    amp_ctx,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Concatenate chosen + rejected sequences in one forward pass and compute DPO loss."""
    items = [(p["chosen_ids"], p["chosen_labels"]) for p in batch] + [
        (p["rejected_ids"], p["rejected_labels"]) for p in batch
    ]
    input_ids, labels, attention_mask = collate_sequences(
        items, pad_token_id=pad_token_id, max_seq_len=cfg.max_seq_len
    )
    tok_count = int(attention_mask.sum().item())
    input_ids = input_ids.to(device)
    labels = labels.to(device)
    attention_mask = attention_mask.to(device)

    with amp_ctx:
        logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        logps = compute_sequence_logprobs(logits, labels)

    n = len(batch)
    pol_c, pol_r = logps[:n], logps[n:]
    ref_c = torch.tensor([p["ref_chosen_logp"] for p in batch], dtype=torch.float32, device=device)
    ref_r = torch.tensor([p["ref_rejected_logp"] for p in batch], dtype=torch.float32, device=device)
    loss, c_rew, r_rew = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=cfg.beta)
    return loss, c_rew, r_rew, tok_count


@torch.inference_mode()
def evaluate_dpo(
    model: torch.nn.Module,
    val_pairs: list[dict],
    pad_token_id: int,
    cfg: DPOConfig,
    device: str,
    amp_ctx,
) -> dict[str, float]:
    model.eval()
    losses, margins, accs = [], [], []
    for start in range(0, len(val_pairs), cfg.micro_batch_size):
        batch = val_pairs[start : start + cfg.micro_batch_size]
        loss, c_rew, r_rew, _ = _forward_pair_batch(
            model, batch, pad_token_id=pad_token_id, cfg=cfg, device=device, amp_ctx=amp_ctx
        )
        diff = c_rew - r_rew
        losses.append(float(loss.item()) * len(batch))
        margins.extend(diff.tolist())
        accs.extend((diff > 0).float().tolist())
    model.train()
    n = max(1, len(val_pairs))
    return {
        "val_loss": round(sum(losses) / n, 4),
        "val_reward_acc": round(sum(accs) / n, 4),
        "val_reward_margin": round(sum(margins) / n, 4),
    }


def export_dpo_hf(
    model: LlamaForCausalLM,
    tok,
    hf_out_dir: Path,
    eot_id: int,
    im_end_id: int,
) -> Path:
    hf_out_dir.mkdir(parents=True, exist_ok=True)
    raw_model = getattr(model, "_orig_mod", model)
    raw_model.config.eos_token_id = im_end_id
    raw_model.config.pad_token_id = eot_id
    raw_model.generation_config = GenerationConfig(
        bos_token_id=getattr(raw_model.config, "bos_token_id", 1),
        eos_token_id=[im_end_id, eot_id],
        pad_token_id=eot_id,
        use_cache=True,
    )
    raw_model.save_pretrained(hf_out_dir)

    tok.eos_token = "<|im_end|>"
    tok.pad_token = EOT_TOKEN
    tok.chat_template = CHATML_TEMPLATE
    tok.save_pretrained(hf_out_dir)
    return hf_out_dir


def plot_dpo_log(log_path: Path, output_path: Path) -> Path | None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Skipping plot: matplotlib is not installed.", flush=True)
        return None

    steps, tr_loss, tr_acc, tr_margin, lrs = [], [], [], [], []
    val_steps, val_loss, val_acc, val_margin = [], [], [], []

    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "train_loss" in row:
            steps.append(row["step"])
            tr_loss.append(row["train_loss"])
            tr_acc.append(row["reward_acc"] * 100.0)
            tr_margin.append(row["reward_margin"])
            lrs.append(row["lr"])
        if "val_loss" in row:
            val_steps.append(row["step"])
            val_loss.append(row["val_loss"])
            val_acc.append(row["val_reward_acc"] * 100.0)
            val_margin.append(row["val_reward_margin"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("TinyLlama 125M Full DPO (UltraFeedback)", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.plot(steps, tr_loss, label="Train DPO loss", alpha=0.8)
    if val_loss:
        ax.plot(val_steps, val_loss, "o-", label="Val DPO loss", linewidth=2, markersize=4)
    ax.set_xlabel("Step")
    ax.set_ylabel("DPO Loss")
    ax.set_title("DPO Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    ax.plot(steps, tr_acc, label="Train acc (%)", alpha=0.7)
    if val_acc:
        ax.plot(val_steps, val_acc, "o-", label="Val acc (%)", linewidth=2, markersize=4)
    ax.axhline(50.0, linestyle="--", color="gray", alpha=0.6)
    ax.set_xlabel("Step")
    ax.set_ylabel("Preference Accuracy (%)")
    ax.set_title("Chosen > Rejected Accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[2]
    ax.plot(steps, tr_margin, color="tab:purple", label="Train margin", alpha=0.8)
    if val_margin:
        ax.plot(val_steps, val_margin, "o-", color="tab:red", label="Val margin", linewidth=2, markersize=4)
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward Margin (chosen - rejected)")
    ax.set_title("Implicit Reward Margin")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def train_dpo(cfg: DPOConfig) -> dict:
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        amp_ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
    else:
        amp_ctx = nullcontext()

    tok = AutoTokenizer.from_pretrained(cfg.model_dir)
    eot_id = tok.convert_tokens_to_ids(EOT_TOKEN)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if eot_id is None or im_end_id is None:
        raise ValueError("Tokenizer missing required special tokens (<|endoftext|>, <|im_end|>).")

    print(f"Loading and filtering {cfg.dataset_name} (max_seq_len={cfg.max_seq_len})...", flush=True)
    t_data = time.perf_counter()
    train_pairs = prepare_dpo_pairs(
        cfg.dataset_name, "train_prefs", tok, max_seq_len=cfg.max_seq_len, max_examples=cfg.max_examples, seed=cfg.seed
    )
    val_pairs = prepare_dpo_pairs(
        cfg.dataset_name, "test_prefs", tok, max_seq_len=cfg.max_seq_len, max_examples=cfg.val_examples, seed=cfg.seed
    )
    print(f"Prepared {len(train_pairs):,} train & {len(val_pairs):,} val pairs in {time.perf_counter() - t_data:.1f}s", flush=True)

    # Load SFT model in fp32 master weights, precompute reference log-probs once before training.
    model = LlamaForCausalLM.from_pretrained(cfg.model_dir, dtype=torch.float32, use_kernels=False).to(device)
    t_ref = time.perf_counter()
    print("Precomputing frozen reference-model log-probabilities...", flush=True)
    precompute_ref_logprobs(
        model, train_pairs, pad_token_id=eot_id, max_seq_len=cfg.max_seq_len,
        batch_size=cfg.ref_batch_size, device=device, amp_ctx=amp_ctx,
    )
    precompute_ref_logprobs(
        model, val_pairs, pad_token_id=eot_id, max_seq_len=cfg.max_seq_len,
        batch_size=cfg.ref_batch_size, device=device, amp_ctx=amp_ctx,
    )
    print(f"Precomputed ref logprobs in {time.perf_counter() - t_ref:.1f}s", flush=True)

    model.train()
    optimizer = build_optimizer(model, cfg)
    grad_accum = max(1, cfg.global_batch_seqs // cfg.micro_batch_size)

    rng = random.Random(cfg.seed)
    preview_batches = make_dpo_batches(train_pairs, cfg.micro_batch_size, random.Random(cfg.seed))
    steps_per_epoch = max(1, len(preview_batches) // grad_accum)
    total_steps = max(1, steps_per_epoch * cfg.epochs)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.out_dir / "dpo_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    init_val = evaluate_dpo(model, val_pairs, eot_id, cfg, device, amp_ctx)
    print(
        f"  [init val] val_loss={init_val['val_loss']:.4f} | "
        f"acc={init_val['val_reward_acc']*100:.1f}% | margin={init_val['val_reward_margin']:.4f}",
        flush=True,
    )
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(json.dumps({"step": 0, **init_val}) + "\n")

    global_step = 0
    tokens_seen = 0
    interval_tokens = 0
    last_val = init_val
    last_train_loss = None
    t_start = time.perf_counter()
    t_interval = t_start

    for epoch in range(cfg.epochs):
        batches = make_dpo_batches(train_pairs, cfg.micro_batch_size, rng)
        num_opt_steps = max(1, len(batches) // grad_accum) if len(batches) >= grad_accum else 1

        for opt_idx in range(num_opt_steps):
            micro_slice = batches[opt_idx * grad_accum : (opt_idx + 1) * grad_accum]
            if not micro_slice:
                break

            lr = get_dpo_lr(global_step, total_steps, cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            step_losses, step_margins, step_accs = [], [], []
            step_pairs = sum(len(mb) for mb in micro_slice)
            step_tokens = 0

            for mb in micro_slice:
                loss, c_rew, r_rew, tok_cnt = _forward_pair_batch(
                    model, mb, pad_token_id=eot_id, cfg=cfg, device=device, amp_ctx=amp_ctx
                )
                weight = len(mb) / max(1, step_pairs)
                (loss * weight).backward()
                diff = c_rew - r_rew
                step_losses.append(float(loss.item()) * len(mb))
                step_margins.extend(diff.tolist())
                step_accs.extend((diff > 0).float().tolist())
                step_tokens += tok_cnt

            grad_norm = 0.0
            if cfg.grad_clip > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
            optimizer.step()

            global_step += 1
            tokens_seen += step_tokens
            interval_tokens += step_tokens
            last_train_loss = sum(step_losses) / max(1, step_pairs)
            tr_acc = sum(step_accs) / max(1, len(step_accs))
            tr_margin = sum(step_margins) / max(1, len(step_margins))

            if global_step % cfg.log_interval == 0 or global_step == 1:
                dt = max(1e-6, time.perf_counter() - t_interval)
                tok_per_sec = interval_tokens / dt
                entry = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "train_loss": round(last_train_loss, 4),
                    "reward_acc": round(tr_acc, 4),
                    "reward_margin": round(tr_margin, 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(lr, 8),
                    "tokens_seen": tokens_seen,
                    "tok_per_sec": round(tok_per_sec, 1),
                    "elapsed_sec": round(time.perf_counter() - t_start, 1),
                }
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(entry) + "\n")
                print(
                    f"epoch {epoch + 1}/{cfg.epochs} step {global_step}/{total_steps} | "
                    f"loss={last_train_loss:.4f} | acc={tr_acc*100:.1f}% | margin={tr_margin:+.3f} | "
                    f"gnorm={grad_norm:.2f} | lr={lr:.2e} | tok/s={tok_per_sec:,.0f}",
                    flush=True,
                )
                interval_tokens = 0
                t_interval = time.perf_counter()

            if global_step % cfg.eval_interval == 0 or global_step == total_steps:
                last_val = evaluate_dpo(model, val_pairs, eot_id, cfg, device, amp_ctx)
                print(
                    f"  [val] step {global_step} | val_loss={last_val['val_loss']:.4f} | "
                    f"acc={last_val['val_reward_acc']*100:.1f}% | margin={last_val['val_reward_margin']:+.4f}",
                    flush=True,
                )
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps({"step": global_step, "tokens_seen": tokens_seen, **last_val}) + "\n")
                t_interval = time.perf_counter()

            if cfg.save_interval > 0 and global_step % cfg.save_interval == 0 and global_step < total_steps:
                export_dpo_hf(model, tok, cfg.out_dir / f"ckpt_{global_step:06d}", eot_id=eot_id, im_end_id=im_end_id)

    final_val = evaluate_dpo(model, val_pairs, eot_id, cfg, device, amp_ctx)
    export_dpo_hf(model, tok, cfg.hf_out_dir, eot_id=eot_id, im_end_id=im_end_id)
    plot_dpo_log(log_path, cfg.out_dir / "dpo_dashboard.png")
    samples = run_chat_samples(model, tok, device=device, im_end_id=im_end_id, eot_id=eot_id)
    (cfg.out_dir / "chat_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    summary = {
        "steps": global_step,
        "epochs": cfg.epochs,
        "train_pairs": len(train_pairs),
        "val_pairs": len(val_pairs),
        "tokens_seen": tokens_seen,
        "init_val": init_val,
        "final_train_loss": round(last_train_loss, 4) if last_train_loss is not None else None,
        "final_val": final_val,
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "hf_out_dir": str(cfg.hf_out_dir),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
    }
    (cfg.out_dir / "dpo_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full DPO for TinyLlama 125M.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast local smoke test on tiny subset.")
    parser.add_argument("--model-dir", type=Path, default=ARTIFACTS_DIR / "hf_sft")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--hf-out-dir", type=Path, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--global-batch-seqs", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--peak-lr", type=float, default=None)
    args = parser.parse_args()

    if args.smoke_test:
        cfg = DPOConfig(
            model_dir=args.model_dir,
            out_dir=args.out_dir or (ARTIFACTS_DIR / "dpo_smoke"),
            hf_out_dir=args.hf_out_dir or (ARTIFACTS_DIR / "hf_dpo_smoke"),
            max_examples=args.max_examples or 12,
            val_examples=4,
            epochs=args.epochs or 1,
            max_seq_len=512,
            global_batch_seqs=args.global_batch_seqs or 4,
            micro_batch_size=args.micro_batch_size or 2,
            ref_batch_size=4,
            beta=args.beta or 0.1,
            log_interval=1,
            eval_interval=2,
            save_interval=0,
        )
    else:
        default_cfg = DPOConfig()
        cfg = DPOConfig(
            model_dir=args.model_dir,
            out_dir=args.out_dir or default_cfg.out_dir,
            hf_out_dir=args.hf_out_dir or default_cfg.hf_out_dir,
            max_examples=args.max_examples if args.max_examples is not None else default_cfg.max_examples,
            epochs=args.epochs or default_cfg.epochs,
            global_batch_seqs=args.global_batch_seqs or default_cfg.global_batch_seqs,
            micro_batch_size=args.micro_batch_size or default_cfg.micro_batch_size,
            beta=args.beta or default_cfg.beta,
            peak_lr=args.peak_lr or default_cfg.peak_lr,
        )

    summary = train_dpo(cfg)
    print(json.dumps(summary, indent=2))
