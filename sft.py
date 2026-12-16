"""Full-parameter Supervised Fine-Tuning (Component 8a) on HuggingFaceTB/smol-smoltalk.

Loads the pretrained HF LlamaForCausalLM export, formats conversations with ChatML
(<|im_start|> / <|im_end|>), masks non-assistant tokens with -100 so loss only trains
assistant completions, trains with AdamW + cosine LR decay under bf16 autocast, logs
telemetry + dashboard plot, and exports an HF chat model with ChatML template.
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

CHATML_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


@dataclass
class SFTConfig:
    model_dir: Path = ARTIFACTS_DIR / "hf_export"
    out_dir: Path = ARTIFACTS_DIR / "sft"
    hf_out_dir: Path = ARTIFACTS_DIR / "hf_sft"
    dataset_name: str = "HuggingFaceTB/smol-smoltalk"
    max_examples: int | None = 64_000
    val_examples: int = 1_000
    epochs: int = 2
    max_seq_len: int = CONTEXT_LENGTH
    global_batch_seqs: int = 64
    micro_batch_size: int = 8
    peak_lr: float = 1e-4
    min_lr_ratio: float = 0.1
    warmup_frac: float = 0.05
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 100
    save_interval: int = 500
    compile_model: bool = False
    seed: int = 42


def _encode_turn(
    role: str, content: str, tok
) -> tuple[list[int], list[int]]:
    """Tokenize one ChatML turn and build aligned labels (-100 outside assistant completion)."""
    header = f"<|im_start|>{role}\n"
    header_ids = tok.encode(header, add_special_tokens=False)

    if role == "assistant":
        body_ids = tok.encode(f"{content}<|im_end|>", add_special_tokens=False)
        nl_ids = tok.encode("\n", add_special_tokens=False)
        ids = header_ids + body_ids + nl_ids
        labels = ([-100] * len(header_ids)) + body_ids + ([-100] * len(nl_ids))
        return ids, labels

    rest_ids = tok.encode(f"{content}<|im_end|>\n", add_special_tokens=False)
    ids = header_ids + rest_ids
    labels = [-100] * len(ids)
    return ids, labels


def format_and_tokenize_chat(
    messages: list[dict],
    tok,
    max_seq_len: int = CONTEXT_LENGTH,
    min_supervised_tokens: int = 4,
) -> dict[str, list[int]] | None:
    """Format multi-turn messages into ChatML tokens and assistant-only labels.

    Keeps as many complete (context + assistant) turn groups as fit inside `max_seq_len`
    so truncated multi-turn dialogues end cleanly at `<|im_end|>`. Falls back to slicing
    the first turn if it exceeds `max_seq_len` while still preserving assistant tokens.
    """
    turn_chunks: list[tuple[list[int], list[int], bool]] = []
    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "")
        if not role:
            continue
        ids, labels = _encode_turn(role, content, tok)
        turn_chunks.append((ids, labels, role == "assistant"))

    if not turn_chunks:
        return None

    # Group non-assistant turns with the assistant turn they lead into.
    groups: list[tuple[list[int], list[int]]] = []
    cur_ids: list[int] = []
    cur_labels: list[int] = []
    for ids, labels, is_assistant in turn_chunks:
        cur_ids.extend(ids)
        cur_labels.extend(labels)
        if is_assistant:
            groups.append((cur_ids, cur_labels))
            cur_ids, cur_labels = [], []

    if not groups:
        return None

    final_ids: list[int] = []
    final_labels: list[int] = []
    for g_ids, g_labels in groups:
        if len(final_ids) + len(g_ids) <= max_seq_len:
            final_ids.extend(g_ids)
            final_labels.extend(g_labels)
        else:
            break

    # If the very first group already exceeded max_seq_len, slice it as long as
    # enough assistant completion tokens remain before cutoff.
    if not final_ids:
        g_ids, g_labels = groups[0]
        final_ids = g_ids[:max_seq_len]
        final_labels = g_labels[:max_seq_len]

    # Shift happens during loss computation (predict labels[1:] from logits[:-1]);
    # require at least `min_supervised_tokens` in labels[1:].
    supervised = sum(1 for x in final_labels[1:] if x != -100)
    if supervised < min_supervised_tokens or len(final_ids) < 2:
        return None

    return {"input_ids": final_ids, "labels": final_labels}


def prepare_sft_examples(
    dataset_name: str,
    split: str,
    tok,
    max_seq_len: int,
    max_examples: int | None,
    seed: int,
) -> list[dict[str, list[int]]]:
    """Load, optionally subsample, and ChatML-tokenize an SFT split."""
    if max_examples is not None and max_examples <= 100:
        ds = load_dataset(dataset_name, split=split, streaming=True).take(max_examples)
    else:
        ds = load_dataset(dataset_name, split=split)
        if max_examples is not None and len(ds) > max_examples:
            ds = ds.shuffle(seed=seed).select(range(max_examples))

    examples: list[dict[str, list[int]]] = []
    for row in ds:
        item = format_and_tokenize_chat(row["messages"], tok, max_seq_len=max_seq_len)
        if item is not None:
            examples.append(item)
    return examples


def collate_sft_batch(
    batch: list[dict[str, list[int]]],
    pad_token_id: int,
    max_seq_len: int,
    pad_to_multiple_of: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamically pad a micro-batch to a tensor-core-friendly length."""
    max_len = max(len(item["input_ids"]) for item in batch)
    if pad_to_multiple_of > 1:
        max_len = min(max_seq_len, ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of)

    bs = len(batch)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = len(item["input_ids"])
        input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
        labels[i, :seq_len] = torch.tensor(item["labels"], dtype=torch.long)
        attention_mask[i, :seq_len] = 1

    return input_ids, labels, attention_mask


def make_epoch_batches(
    examples: list[dict[str, list[int]]],
    micro_batch_size: int,
    rng: random.Random,
    bucket_size: int = 512,
) -> list[list[dict[str, list[int]]]]:
    """Create shuffled micro-batches with local length bucketing to cut padding waste."""
    order = list(range(len(examples)))
    rng.shuffle(order)

    batches: list[list[dict[str, list[int]]]] = []
    for start in range(0, len(order), bucket_size):
        chunk = order[start : start + bucket_size]
        chunk.sort(key=lambda idx: len(examples[idx]["input_ids"]))
        for b_start in range(0, len(chunk), micro_batch_size):
            batch_idxs = chunk[b_start : b_start + micro_batch_size]
            if len(batch_idxs) == micro_batch_size or len(examples) < micro_batch_size:
                batches.append([examples[idx] for idx in batch_idxs])

    rng.shuffle(batches)
    return batches


def get_cosine_lr(step: int, total_steps: int, cfg: SFTConfig) -> float:
    """Linear warmup followed by cosine decay down to `peak_lr * min_lr_ratio`."""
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


def build_optimizer(model: torch.nn.Module, cfg: SFTConfig) -> torch.optim.AdamW:
    """Create AdamW with weight decay only on 2D+ weight tensors."""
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


def compute_masked_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    reduction: str = "mean",
) -> tuple[torch.Tensor, int]:
    """Compute next-token cross-entropy in fp32 on supervised tokens only."""
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:].reshape(-1)
    keep = shift_labels != -100
    valid_tokens = int(keep.sum().item())
    if valid_tokens == 0:
        return logits.sum() * 0.0, 0
    selected_logits = shift_logits.reshape(-1, shift_logits.size(-1))[keep].float()
    loss = F.cross_entropy(selected_logits, shift_labels[keep], reduction=reduction)
    return loss, valid_tokens


@torch.inference_mode()
def evaluate_sft(
    model: torch.nn.Module,
    val_examples: list[dict[str, list[int]]],
    pad_token_id: int,
    cfg: SFTConfig,
    device: str,
    amp_ctx,
) -> tuple[float, float]:
    """Evaluate token-weighted mean cross-entropy and perplexity on assistant tokens."""
    model.eval()
    total_loss_sum = 0.0
    total_tokens = 0
    for start in range(0, len(val_examples), cfg.micro_batch_size):
        batch = val_examples[start : start + cfg.micro_batch_size]
        input_ids, labels, attention_mask = collate_sft_batch(
            batch, pad_token_id=pad_token_id, max_seq_len=cfg.max_seq_len
        )
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attention_mask = attention_mask.to(device)
        with amp_ctx:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            loss_sum, valid_tokens = compute_masked_sft_loss(logits, labels, reduction="sum")
        total_loss_sum += float(loss_sum.item())
        total_tokens += valid_tokens

    model.train()
    mean_loss = total_loss_sum / max(1, total_tokens)
    ppl = math.exp(min(mean_loss, 20.0))
    return mean_loss, ppl


def export_sft_hf(
    model: LlamaForCausalLM,
    tok,
    hf_out_dir: Path,
    eot_id: int,
    im_end_id: int,
) -> Path:
    """Save fine-tuned HF weights, ChatML tokenizer config, and multi-EOS generation config."""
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


def plot_sft_log(log_path: Path, output_path: Path) -> Path | None:
    """Plot SFT train/val loss, perplexity, and LR/grad norm into a PNG dashboard."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Skipping plot: matplotlib is not installed.", flush=True)
        return None

    steps, train_loss, lrs, grad_norms = [], [], [], []
    val_steps, val_loss, val_ppl = [], [], []

    for line in log_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if "train_loss" in row:
            steps.append(row["step"])
            train_loss.append(row["train_loss"])
            lrs.append(row["lr"])
            grad_norms.append(row.get("grad_norm", 0.0))
        if "val_loss" in row:
            val_steps.append(row["step"])
            val_loss.append(row["val_loss"])
            val_ppl.append(row["ppl"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle("TinyLlama 125M Full SFT (smol-smoltalk)", fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.plot(steps, train_loss, label="Train loss", alpha=0.8)
    if val_loss:
        ax.plot(val_steps, val_loss, "o-", label="Val loss", linewidth=2, markersize=4)
    ax.set_xlabel("Step")
    ax.set_ylabel("Assistant CE Loss")
    ax.set_title("Loss Curve")
    ax.grid(True, alpha=0.3)
    ax.legend()

    ax = axes[1]
    if val_ppl:
        ax.plot(val_steps, val_ppl, "o-", color="tab:orange", linewidth=2, markersize=4)
    ax.set_xlabel("Step")
    ax.set_ylabel("Assistant Perplexity")
    ax.set_title("Validation Perplexity")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    ax.plot(steps, lrs, color="tab:green", label="LR")
    ax.set_xlabel("Step")
    ax.set_ylabel("Learning rate", color="tab:green")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(steps, grad_norms, color="tab:red", alpha=0.45, label="Grad norm")
    ax2.set_ylabel("Grad norm", color="tab:red")
    ax.set_title("Cosine LR & Grad Norm")

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def run_chat_samples(
    model: LlamaForCausalLM,
    tok,
    device: str,
    im_end_id: int,
    eot_id: int,
) -> list[dict[str, str]]:
    """Run deterministic greedy chat completions as a quick qualitative sanity check."""
    prompts = [
        "Explain what gravity is in two simple sentences.",
        "Write a Python function that checks if a number is even.",
    ]
    model.eval()
    outputs: list[dict[str, str]] = []
    with torch.inference_mode():
        for p in prompts:
            text = f"<|im_start|>user\n{p}<|im_end|>\n<|im_start|>assistant\n"
            ids = torch.tensor([tok.encode(text, add_special_tokens=False)], dtype=torch.long, device=device)
            gen = model.generate(
                ids,
                max_new_tokens=96,
                do_sample=False,
                eos_token_id=[im_end_id, eot_id],
                pad_token_id=eot_id,
            )
            reply_ids = gen[0, ids.size(1) :].tolist()
            reply = tok.decode(reply_ids, skip_special_tokens=False)
            outputs.append({"prompt": p, "reply": reply})
    model.train()
    return outputs


def train_sft(cfg: SFTConfig) -> dict:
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
        raise ValueError("Tokenizer is missing required special tokens (<|endoftext|>, <|im_end|>).")

    print(f"Loading and tokenizing {cfg.dataset_name} (max_seq_len={cfg.max_seq_len})...", flush=True)
    t_data = time.perf_counter()
    train_examples = prepare_sft_examples(
        cfg.dataset_name, "train", tok, max_seq_len=cfg.max_seq_len, max_examples=cfg.max_examples, seed=cfg.seed
    )
    val_examples = prepare_sft_examples(
        cfg.dataset_name, "test", tok, max_seq_len=cfg.max_seq_len, max_examples=cfg.val_examples, seed=cfg.seed
    )
    total_train_toks_per_epoch = sum(len(ex["input_ids"]) for ex in train_examples)
    total_asst_toks_per_epoch = sum(sum(1 for l in ex["labels"][1:] if l != -100) for ex in train_examples)
    print(
        f"Prepared {len(train_examples):,} train & {len(val_examples):,} val chats in "
        f"{time.perf_counter() - t_data:.1f}s "
        f"({total_train_toks_per_epoch / 1e6:.2f}M total toks, {total_asst_toks_per_epoch / 1e6:.2f}M assistant toks/epoch).",
        flush=True,
    )

    # Keep master weights in fp32 and execute forward/backward in bf16 autocast so small
    # SFT LR updates (~1e-4) never underflow bf16 mantissa precision.
    raw_model = LlamaForCausalLM.from_pretrained(
        cfg.model_dir, dtype=torch.float32, use_kernels=False
    ).to(device)
    model: torch.nn.Module = torch.compile(raw_model) if (cfg.compile_model and device == "cuda") else raw_model
    model.train()

    optimizer = build_optimizer(raw_model, cfg)
    grad_accum = max(1, cfg.global_batch_seqs // cfg.micro_batch_size)

    rng = random.Random(cfg.seed)
    epoch_batches_preview = make_epoch_batches(train_examples, cfg.micro_batch_size, random.Random(cfg.seed))
    steps_per_epoch = max(1, len(epoch_batches_preview) // grad_accum)
    total_steps = max(1, steps_per_epoch * cfg.epochs)

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = cfg.out_dir / "sft_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    # Initial baseline val loss before SFT updates
    init_val_loss, init_val_ppl = evaluate_sft(model, val_examples, eot_id, cfg, device, amp_ctx)
    print(f"  [init val] val_loss={init_val_loss:.4f} | ppl={init_val_ppl:.2f}", flush=True)
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(json.dumps({"step": 0, "val_loss": round(init_val_loss, 4), "ppl": round(init_val_ppl, 2)}) + "\n")

    global_step = 0
    tokens_seen = 0
    asst_tokens_seen = 0
    interval_tokens = 0
    last_train_loss = None
    last_val_loss = init_val_loss
    last_val_ppl = init_val_ppl
    t_start = time.perf_counter()
    t_interval = t_start

    for epoch in range(cfg.epochs):
        batches = make_epoch_batches(train_examples, cfg.micro_batch_size, rng)
        num_opt_steps = max(1, len(batches) // grad_accum) if len(batches) >= grad_accum else 1

        for opt_idx in range(num_opt_steps):
            micro_slice = batches[opt_idx * grad_accum : (opt_idx + 1) * grad_accum]
            if not micro_slice:
                break

            lr = get_cosine_lr(global_step, total_steps, cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            accum_loss_sum = 0.0
            accum_valid_tokens = 0
            step_total_tokens = 0

            # Pre-count valid assistant tokens across this global step for exact gradient weighting
            step_tensors = []
            for mb in micro_slice:
                input_ids, labels, attention_mask = collate_sft_batch(
                    mb, pad_token_id=eot_id, max_seq_len=cfg.max_seq_len
                )
                valid_toks = int((labels[:, 1:] != -100).sum().item())
                accum_valid_tokens += valid_toks
                step_total_tokens += int(attention_mask.sum().item())
                step_tensors.append((input_ids, labels, attention_mask, valid_toks))

            if accum_valid_tokens == 0:
                continue

            for input_ids, labels, attention_mask, valid_toks in step_tensors:
                if valid_toks == 0:
                    continue
                input_ids = input_ids.to(device)
                labels = labels.to(device)
                attention_mask = attention_mask.to(device)
                with amp_ctx:
                    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
                    loss_sum, _ = compute_masked_sft_loss(logits, labels, reduction="sum")
                scaled_loss = loss_sum / accum_valid_tokens
                scaled_loss.backward()
                accum_loss_sum += float(loss_sum.item())

            grad_norm = 0.0
            if cfg.grad_clip > 0:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip))
            optimizer.step()

            global_step += 1
            tokens_seen += step_total_tokens
            asst_tokens_seen += accum_valid_tokens
            interval_tokens += step_total_tokens
            last_train_loss = accum_loss_sum / accum_valid_tokens

            if global_step % cfg.log_interval == 0 or global_step == 1:
                dt = max(1e-6, time.perf_counter() - t_interval)
                tok_per_sec = interval_tokens / dt
                entry = {
                    "step": global_step,
                    "epoch": epoch + 1,
                    "train_loss": round(last_train_loss, 4),
                    "grad_norm": round(grad_norm, 4),
                    "lr": round(lr, 8),
                    "tokens_seen": tokens_seen,
                    "asst_tokens_seen": asst_tokens_seen,
                    "tok_per_sec": round(tok_per_sec, 1),
                    "elapsed_sec": round(time.perf_counter() - t_start, 1),
                }
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(json.dumps(entry) + "\n")
                print(
                    f"epoch {epoch + 1}/{cfg.epochs} step {global_step}/{total_steps} | "
                    f"loss={last_train_loss:.4f} | gnorm={grad_norm:.2f} | "
                    f"lr={lr:.2e} | tok/s={tok_per_sec:,.0f}",
                    flush=True,
                )
                interval_tokens = 0
                t_interval = time.perf_counter()

            if global_step % cfg.eval_interval == 0 or global_step == total_steps:
                last_val_loss, last_val_ppl = evaluate_sft(model, val_examples, eot_id, cfg, device, amp_ctx)
                print(f"  [val] step {global_step} | val_loss={last_val_loss:.4f} | ppl={last_val_ppl:.2f}", flush=True)
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(
                        json.dumps(
                            {
                                "step": global_step,
                                "tokens_seen": tokens_seen,
                                "val_loss": round(last_val_loss, 4),
                                "ppl": round(last_val_ppl, 2),
                            }
                        )
                        + "\n"
                    )
                t_interval = time.perf_counter()

            if cfg.save_interval > 0 and global_step % cfg.save_interval == 0 and global_step < total_steps:
                ckpt_dir = cfg.out_dir / f"ckpt_{global_step:06d}"
                export_sft_hf(raw_model, tok, ckpt_dir, eot_id=eot_id, im_end_id=im_end_id)

    final_val_loss, final_val_ppl = evaluate_sft(model, val_examples, eot_id, cfg, device, amp_ctx)
    export_sft_hf(raw_model, tok, cfg.hf_out_dir, eot_id=eot_id, im_end_id=im_end_id)
    plot_sft_log(log_path, cfg.out_dir / "sft_dashboard.png")
    samples = run_chat_samples(raw_model, tok, device=device, im_end_id=im_end_id, eot_id=eot_id)
    (cfg.out_dir / "chat_samples.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")

    summary = {
        "steps": global_step,
        "epochs": cfg.epochs,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "tokens_seen": tokens_seen,
        "asst_tokens_seen": asst_tokens_seen,
        "init_val_loss": round(init_val_loss, 4),
        "init_val_ppl": round(init_val_ppl, 2),
        "final_train_loss": round(last_train_loss, 4) if last_train_loss is not None else None,
        "final_val_loss": round(final_val_loss, 4),
        "final_val_ppl": round(final_val_ppl, 2),
        "elapsed_sec": round(time.perf_counter() - t_start, 1),
        "hf_out_dir": str(cfg.hf_out_dir),
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
    }
    (cfg.out_dir / "sft_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full SFT for TinyLlama 125M.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast local smoke test on tiny subset.")
    parser.add_argument("--model-dir", type=Path, default=ARTIFACTS_DIR / "hf_export")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--hf-out-dir", type=Path, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--global-batch-seqs", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--peak-lr", type=float, default=None)
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        cfg = SFTConfig(
            model_dir=args.model_dir,
            out_dir=args.out_dir or (ARTIFACTS_DIR / "sft_smoke"),
            hf_out_dir=args.hf_out_dir or (ARTIFACTS_DIR / "hf_sft_smoke"),
            max_examples=args.max_examples or 16,
            val_examples=4,
            epochs=args.epochs or 1,
            max_seq_len=256,
            global_batch_seqs=args.global_batch_seqs or 4,
            micro_batch_size=args.micro_batch_size or 2,
            log_interval=1,
            eval_interval=2,
            save_interval=0,
        )
    else:
        default_cfg = SFTConfig()
        cfg = SFTConfig(
            model_dir=args.model_dir,
            out_dir=args.out_dir or default_cfg.out_dir,
            hf_out_dir=args.hf_out_dir or default_cfg.hf_out_dir,
            max_examples=args.max_examples if args.max_examples is not None else default_cfg.max_examples,
            epochs=args.epochs or default_cfg.epochs,
            global_batch_seqs=args.global_batch_seqs or default_cfg.global_batch_seqs,
            micro_batch_size=args.micro_batch_size or default_cfg.micro_batch_size,
            peak_lr=args.peak_lr or default_cfg.peak_lr,
            compile_model=args.compile,
        )

    summary = train_sft(cfg)
    print(json.dumps(summary, indent=2))
