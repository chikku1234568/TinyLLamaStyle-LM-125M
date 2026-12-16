from contextlib import nullcontext
import json
import numpy as np
import pytest
import torch

from config import ModelConfig
from data.loader import ShardDataset
from model.llama import TinyLlama
from train import TrainConfig, build_optimizer, get_lr, save_checkpoint, train, train_step


def test_lr_schedules_wsd_and_cosine():
    wsd = TrainConfig(max_steps=100, warmup_steps=10, schedule="wsd", wsd_decay_frac=0.20, peak_lr=1e-3, min_lr=0.0)
    assert get_lr(0, wsd) == pytest.approx(1e-4)
    assert get_lr(9, wsd) == pytest.approx(1e-3)
    assert get_lr(50, wsd) == pytest.approx(1e-3)   # stable plateau
    assert get_lr(79, wsd) == pytest.approx(1e-3)   # start of final 20%
    assert get_lr(99, wsd) < get_lr(85, wsd)
    assert get_lr(99, wsd) == pytest.approx(0.0, abs=1e-4)

    cos = TrainConfig(max_steps=100, warmup_steps=10, schedule="cosine", peak_lr=1e-3, min_lr=1e-4)
    assert cos.min_lr <= get_lr(55, cos) <= cos.peak_lr
    assert get_lr(99, cos) < get_lr(50, cos)


def test_optimizer_weight_decay_groups():
    cfg = ModelConfig(vocab_size=128, max_seq_len=32, num_layers=2, d_model=64, num_heads=4, num_kv_heads=2, d_ff=192)
    m = TinyLlama(cfg)
    opt = build_optimizer(m, TrainConfig(weight_decay=0.01))

    decayed = [p for g in opt.param_groups if g["weight_decay"] > 0 for p in g["params"]]
    not_decayed = [p for g in opt.param_groups if g["weight_decay"] == 0 for p in g["params"]]

    assert len(decayed) > 0 and len(not_decayed) > 0
    assert all(p.ndim >= 2 for p in decayed)
    assert all(p.ndim < 2 for p in not_decayed)
    assert len(decayed) + len(not_decayed) == len(list(m.parameters()))


def test_train_step_decreases_loss_and_checkpoint_resume(tmp_path):
    torch.manual_seed(0)
    # Repeating tiny binary shard so a small model memorizes quickly
    pattern = np.tile(np.arange(32, dtype=np.uint16), 20)
    (tmp_path / "train_000.bin").write_bytes(pattern.tobytes())

    m_cfg = ModelConfig(vocab_size=64, max_seq_len=32, num_layers=2, d_model=64, num_heads=4, num_kv_heads=2, d_ff=192)
    t_cfg = TrainConfig(
        shards_dir=tmp_path,
        out_dir=tmp_path / "ckpt",
        max_steps=10,
        warmup_steps=2,
        global_batch_seqs=4,
        micro_batch_size=2,
        context_length=16,
        peak_lr=3e-3,
    )

    ds = ShardDataset(tmp_path, split="train")
    m = TinyLlama(m_cfg)
    opt = build_optimizer(m, t_cfg)

    loss, grad_norm = train_step(m, opt, ds, t_cfg, "cpu", nullcontext(), return_grad_norm=True)
    assert np.isfinite(loss) and grad_norm > 0.0
    losses = [loss] + [train_step(m, opt, ds, t_cfg, "cpu", nullcontext()) for _ in range(7)]
    assert losses[-1] < losses[0]

    ckpt_path = tmp_path / "ckpt" / "test.pt"
    save_checkpoint(ckpt_path, m, opt, step=8, tokens_seen=512, model_cfg=m_cfg, train_cfg=t_cfg)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m2 = TinyLlama(m_cfg)
    m2.load_state_dict(ckpt["model"])
    x = torch.randint(0, 64, (1, 16))
    with torch.no_grad():
        assert torch.allclose(m.eval()(x), m2.eval()(x))


def test_train_loop_telemetry_and_checkpoint_pruning(tmp_path):
    shards_dir = tmp_path / "shards"
    shards_dir.mkdir()
    pattern = np.tile(np.arange(64, dtype=np.uint16), 20)
    (shards_dir / "train_000.bin").write_bytes(pattern.tobytes())
    (shards_dir / "val_000.bin").write_bytes(pattern[:256].tobytes())

    m_cfg = ModelConfig(vocab_size=64, max_seq_len=32, num_layers=1, d_model=64, num_heads=4, num_kv_heads=2, d_ff=128)
    out_dir = tmp_path / "out"
    t_cfg = TrainConfig(
        shards_dir=shards_dir,
        out_dir=out_dir,
        tokenizer_path=None,
        max_steps=4,
        warmup_steps=1,
        global_batch_seqs=2,
        micro_batch_size=2,
        context_length=16,
        log_interval=1,
        eval_interval=2,
        eval_batches=1,
        sample_interval=0,
        save_interval=1,
        keep_last_checkpoints=2,
    )
    summary = train(m_cfg, t_cfg)
    assert summary["final_val_loss"] is not None

    ckpts = sorted(out_dir.glob("ckpt_*.pt"))
    assert [c.name for c in ckpts] == ["ckpt_000003.pt", "ckpt_000004.pt"]

    rows = [json.loads(line) for line in (out_dir / "train_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("grad_norm" in r and "mfu_pct" in r for r in rows)
    assert any("val_loss" in r and "ppl" in r for r in rows)


def test_plot_metrics_dashboard(tmp_path):
    pytest.importorskip("matplotlib")
    from plot_metrics import plot_training_log

    log_path = tmp_path / "train_log.jsonl"
    log_path.write_text(
        "\n".join([
            json.dumps({"step": 1, "train_loss": 10.4, "grad_norm": 1.2, "lr": 1e-3, "tokens_seen": 1024, "mfu_pct": 25.0}),
            json.dumps({"step": 2, "train_loss": 9.8, "grad_norm": 0.9, "lr": 2e-3, "tokens_seen": 2048, "mfu_pct": 26.0}),
            json.dumps({"step": 2, "tokens_seen": 2048, "val_loss": 9.9, "ppl": 19930.0}),
        ]) + "\n",
        encoding="utf-8",
    )
    out_png = plot_training_log(log_path, tmp_path / "dash.png")
    assert out_png.exists() and out_png.stat().st_size > 1000
