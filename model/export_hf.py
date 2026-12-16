"""Export TinyLlama checkpoint to Hugging Face `LlamaForCausalLM` format (Component 6)."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from config import ARTIFACTS_DIR, EOT_TOKEN, HF_TOKENIZER_PATH, ModelConfig
from model.llama import TinyLlama


def to_hf_config(cfg: ModelConfig) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.d_model,
        intermediate_size=cfg.d_ff,
        num_hidden_layers=cfg.num_layers,
        num_attention_heads=cfg.num_heads,
        num_key_value_heads=cfg.num_kv_heads,
        max_position_embeddings=cfg.max_seq_len,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_theta=cfg.rope_theta,
        tie_word_embeddings=cfg.tie_word_embeddings,
        attention_bias=False,
        mlp_bias=False,
        eos_token_id=256,
    )


def to_hf_model(model: TinyLlama) -> LlamaForCausalLM:
    """Create an HF `LlamaForCausalLM` populated with `model`'s weights."""
    hf_cfg = to_hf_config(model.cfg)
    hf_model = LlamaForCausalLM(hf_cfg)
    hf_model.to(dtype=next(model.parameters()).dtype)

    ours_sd = model.state_dict()
    hf_sd = hf_model.state_dict()

    with torch.no_grad():
        hf_sd["model.embed_tokens.weight"].copy_(ours_sd["embed_tokens.weight"])
        hf_sd["model.norm.weight"].copy_(ours_sd["norm.weight"])
        for i in range(model.cfg.num_layers):
            for name in (
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ):
                hf_sd[f"model.layers.{i}.{name}"].copy_(ours_sd[f"layers.{i}.{name}"])

    if model.cfg.tie_word_embeddings:
        hf_model.tie_weights()
    return hf_model


def export_to_hf(
    model: TinyLlama,
    output_dir: Path,
    tokenizer_path: Path = HF_TOKENIZER_PATH,
) -> Path:
    """Save HF `LlamaForCausalLM` weights + tokenizer files into `output_dir` for vLLM."""
    output_dir.mkdir(parents=True, exist_ok=True)
    hf_model = to_hf_model(model)
    hf_model.save_pretrained(output_dir)

    if tokenizer_path.exists():
        shutil.copy2(tokenizer_path, output_dir / "tokenizer.json")
        tok_cfg = {
            "tokenizer_class": "PreTrainedTokenizerFast",
            "eos_token": EOT_TOKEN,
            "bos_token": None,
            "unk_token": None,
            "pad_token": EOT_TOKEN,
        }
        (output_dir / "tokenizer_config.json").write_text(
            json.dumps(tok_cfg, indent=2), encoding="utf-8"
        )
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a TinyLlama checkpoint to HF format.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR / "hf_export")
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"]) if "model_config" in ckpt else ModelConfig()
    model = TinyLlama(cfg)
    model.load_state_dict(ckpt["model"])
    out = export_to_hf(model, args.output_dir)
    print(f"Exported HF model to {out}")
