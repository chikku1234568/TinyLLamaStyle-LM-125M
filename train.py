"""Pre-training loop for TinyLlama (Component 5): AdamW, WSD/Cosine LR, AMP, Checkpoint/Resume.

Core training math (`get_lr`, `build_optimizer`, `train_step`) is left for Srikar to implement.
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from config import ARTIFACTS_DIR, HF_TOKENIZER_PATH, ModelConfig, SHARDS_DIR
from data.loader import ShardDataset
from model.llama import TinyLlama


@dataclass
class TrainConfig:
    shards_dir: Path = SHARDS_DIR
    out_dir: Path = ARTIFACTS_DIR / "checkpoints"
    tokenizer_path: Path | None = HF_TOKENIZER_PATH
    max_steps: int = 3800
    warmup_steps: int = 200
    schedule: str = "wsd"  # "wsd" or "cosine"
    wsd_decay_frac: float = 0.20
    peak_lr: float = 3e-3
    min_lr: float = 0.0
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    global_batch_seqs: int = 512
    micro_batch_size: int = 32
    context_length: int = 1024
    log_interval: int = 10
    eval_interval: int = 100
    eval_batches: int = 20
    sample_interval: int = 500
    save_interval: int = 500
    keep_last_checkpoints: int = 2
    compile_model: bool = False
    resume: Path | None = None
    seed: int = 42


def get_lr(step: int, cfg: TrainConfig) -> float:
    """Compute learning rate for `step` (0-indexed) under WSD or cosine schedule."""
    if cfg.warmup_steps > 0 and step < cfg.warmup_steps:
        return cfg.peak_lr * (step + 1) / cfg.warmup_steps
    if step >= cfg.max_steps:
        return cfg.min_lr

    if cfg.schedule == "wsd":
        decay_steps = max(1, int(cfg.max_steps * cfg.wsd_decay_frac))
        decay_start = max(cfg.warmup_steps, cfg.max_steps - decay_steps)
        if step < decay_start:
            return cfg.peak_lr
        progress = min(1.0, (step + 1 - decay_start) / max(1, cfg.max_steps - decay_start))
        return cfg.peak_lr - progress * (cfg.peak_lr - cfg.min_lr)

    if cfg.schedule == "cosine":
        denom = max(1, cfg.max_steps - cfg.warmup_steps)
        progress = min(1.0, (step + 1 - cfg.warmup_steps) / denom)
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return cfg.min_lr + coeff * (cfg.peak_lr - cfg.min_lr)

    raise ValueError(f"Unknown schedule: {cfg.schedule}")


def build_optimizer(model: TinyLlama, cfg: TrainConfig) -> torch.optim.AdamW:
    """Create AdamW with weight decay ONLY on 2D+ tensors (exclude 1D RMSNorm weights)."""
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


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    train_data: ShardDataset,
    cfg: TrainConfig,
    device: str,
    amp_ctx,
    return_grad_norm: bool = False,
) -> float | tuple[float, float]:
    """Run one global optimizer step across `grad_accum_steps` micro-batches, clip grads, return loss."""
    grad_accum = max(1, cfg.global_batch_seqs // cfg.micro_batch_size)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0

    for _ in range(grad_accum):
        x, y = train_data.get_batch(cfg.micro_batch_size, cfg.context_length, device)
        with amp_ctx:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        (loss / grad_accum).backward()
        total_loss += float(loss.item()) / grad_accum

    grad_norm = 0.0
    if cfg.grad_clip > 0:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip))
    optimizer.step()
    if return_grad_norm:
        return total_loss, grad_norm
    return total_loss


@torch.inference_mode()
def evaluate_val_loss(
    model: torch.nn.Module,
    val_data: ShardDataset,
    cfg: TrainConfig,
    device: str,
    amp_ctx,
) -> float:
    model.eval()
    losses = []
    for _ in range(cfg.eval_batches):
        x, y = val_data.get_batch(cfg.micro_batch_size, cfg.context_length, device)
        with amp_ctx:
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


def save_checkpoint(
    path: Path,
    model: TinyLlama,
    optimizer: torch.optim.AdamW,
    step: int,
    tokens_seen: int,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    raw_model = getattr(model, "_orig_mod", model)
    torch.save(
        {
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "tokens_seen": tokens_seen,
            "model_config": asdict(model_cfg),
            "train_config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(train_cfg).items()},
        },
        tmp,
    )
    tmp.replace(path)


def train(model_cfg: ModelConfig, train_cfg: TrainConfig) -> dict:
    torch.manual_seed(train_cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.set_float32_matmul_precision("high")
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16)
    else:
        amp_ctx = nullcontext()

    train_data = ShardDataset(train_cfg.shards_dir, split="train")
    val_data = ShardDataset(train_cfg.shards_dir, split="val")

    raw_model = TinyLlama(model_cfg).to(device)
    optimizer = build_optimizer(raw_model, train_cfg)

    start_step = 0
    tokens_seen = 0
    if train_cfg.resume is not None:
        ckpt = torch.load(train_cfg.resume, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = ckpt["step"]
        tokens_seen = ckpt["tokens_seen"]

    model: torch.nn.Module = (
        torch.compile(raw_model) if (train_cfg.compile_model and device == "cuda") else raw_model
    )
    model.train()

    train_cfg.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = train_cfg.out_dir / "train_log.jsonl"
    grad_accum = max(1, train_cfg.global_batch_seqs // train_cfg.micro_batch_size)
    tokens_per_step = grad_accum * train_cfg.micro_batch_size * train_cfg.context_length
    flops_per_token = 6 * sum(p.numel() for p in raw_model.parameters()) + (
        12 * model_cfg.num_layers * train_cfg.context_length * model_cfg.d_model
    )

    tok = None
    if train_cfg.tokenizer_path and Path(train_cfg.tokenizer_path).exists():
        from tokenizers import Tokenizer as HFTokenizer

        tok = HFTokenizer.from_file(str(train_cfg.tokenizer_path))

    last_val_loss = None
    last_train_loss = None
    t_start = time.perf_counter()
    t_interval = t_start

    for step in range(start_step, train_cfg.max_steps):
        lr = get_lr(step, train_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        loss, grad_norm = train_step(
            model, optimizer, train_data, train_cfg, device, amp_ctx, return_grad_norm=True
        )
        tokens_seen += tokens_per_step
        last_train_loss = loss

        if (step + 1) % train_cfg.log_interval == 0 or step == start_step:
            dt = max(1e-6, time.perf_counter() - t_interval)
            steps_done = 1 if step == start_step else train_cfg.log_interval
            tok_per_sec = (steps_done * tokens_per_step) / dt
            tflops = (tok_per_sec * flops_per_token) / 1e12
            mfu_pct = (tflops / 989.0) * 100.0
            entry = {
                "step": step + 1,
                "train_loss": round(loss, 4),
                "grad_norm": round(grad_norm, 4),
                "lr": round(lr, 8),
                "tokens_seen": tokens_seen,
                "tok_per_sec": round(tok_per_sec, 1),
                "tflops": round(tflops, 2),
                "mfu_pct": round(mfu_pct, 2),
                "elapsed_sec": round(time.perf_counter() - t_start, 1),
            }
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(entry) + "\n")
            print(
                f"step {step + 1}/{train_cfg.max_steps} | loss={loss:.4f} | gnorm={grad_norm:.2f} | "
                f"lr={lr:.2e} | tok/s={tok_per_sec:,.0f} | mfu={mfu_pct:.1f}%",
                flush=True,
            )
            t_interval = time.perf_counter()

        if (step + 1) % train_cfg.eval_interval == 0 or (step + 1) == train_cfg.max_steps:
            val_loss = evaluate_val_loss(model, val_data, train_cfg, device, amp_ctx)
            last_val_loss = val_loss
            ppl = math.exp(min(val_loss, 20.0))
            print(f"  [val] step {step + 1} | val_loss={val_loss:.4f} | ppl={ppl:.2f}", flush=True)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(
                    json.dumps(
                        {
                            "step": step + 1,
                            "tokens_seen": tokens_seen,
                            "val_loss": round(val_loss, 4),
                            "ppl": round(ppl, 2),
                        }
                    )
                    + "\n"
                )
            t_interval = time.perf_counter()

        if tok is not None and train_cfg.sample_interval > 0 and (
            (step + 1) % train_cfg.sample_interval == 0 or (step + 1) == train_cfg.max_steps
        ):
            raw_model.eval()
            prompt = "The history of science shows that"
            prompt_ids = torch.tensor([tok.encode(prompt, add_special_tokens=False).ids], dtype=torch.long, device=device)
            with amp_ctx:
                out_ids = raw_model.generate(prompt_ids, max_new_tokens=40, eos_token_id=256, temperature=0.0)
            sample_text = tok.decode(out_ids[0].tolist(), skip_special_tokens=False)
            raw_model.train()
            print(f"  [sample] {sample_text!r}", flush=True)
            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step + 1, "sample": sample_text}) + "\n")
            t_interval = time.perf_counter()

        if (step + 1) % train_cfg.save_interval == 0 or (step + 1) == train_cfg.max_steps:
            save_checkpoint(
                train_cfg.out_dir / f"ckpt_{step + 1:06d}.pt",
                raw_model,
                optimizer,
                step + 1,
                tokens_seen,
                model_cfg,
                train_cfg,
            )
            if train_cfg.keep_last_checkpoints > 0:
                ckpts = sorted(train_cfg.out_dir.glob("ckpt_*.pt"))
                for old in ckpts[: -train_cfg.keep_last_checkpoints]:
                    old.unlink(missing_ok=True)

    return {"final_train_loss": last_train_loss, "final_val_loss": last_val_loss, "tokens_seen": tokens_seen}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pretrain TinyLlama.")
    parser.add_argument("--smoke-test", action="store_true", help="Fast CPU smoke test on a tiny model.")
    parser.add_argument("--schedule", choices=["wsd", "cosine"], default="wsd")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--micro-batch-size", type=int, default=None)
    parser.add_argument("--shards-dir", type=Path, default=SHARDS_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--keep-last-checkpoints", type=int, default=2)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    args = parser.parse_args()

    if args.smoke_test:
        m_cfg = ModelConfig(
            max_seq_len=128,
            num_layers=4,
            d_model=128,
            num_heads=4,
            num_kv_heads=2,
            d_ff=384,
        )
        t_cfg = TrainConfig(
            shards_dir=args.shards_dir,
            out_dir=args.out_dir or (ARTIFACTS_DIR / "smoke_test"),
            max_steps=args.max_steps or 15,
            warmup_steps=3,
            schedule=args.schedule,
            global_batch_seqs=4,
            micro_batch_size=args.micro_batch_size or 2,
            context_length=128,
            log_interval=1,
            eval_interval=5,
            eval_batches=2,
            save_interval=15,
            keep_last_checkpoints=args.keep_last_checkpoints,
            resume=args.resume,
        )
    else:
        m_cfg = ModelConfig()
        t_cfg = TrainConfig(
            shards_dir=args.shards_dir,
            out_dir=args.out_dir or (ARTIFACTS_DIR / "checkpoints"),
            schedule=args.schedule,
            max_steps=args.max_steps or 3800,
            micro_batch_size=args.micro_batch_size or 32,
            keep_last_checkpoints=args.keep_last_checkpoints,
            compile_model=args.compile,
            resume=args.resume,
        )

    summary = train(m_cfg, t_cfg)
    print(json.dumps(summary, indent=2))
