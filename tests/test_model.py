import pytest
import torch

from config import ModelConfig
from model.llama import TinyLlama


def test_125m_parameter_count_and_tied_embeddings():
    cfg = ModelConfig()
    m = TinyLlama(cfg)

    assert m.lm_head.weight is m.embed_tokens.weight
    unique_params = sum(p.numel() for p in m.parameters())
    assert unique_params == 125_077_824


def test_forward_shapes_and_causality():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=256,
        max_seq_len=64,
        num_layers=2,
        d_model=192,
        num_heads=6,
        num_kv_heads=2,
        d_ff=512,
    )
    m = TinyLlama(cfg).eval()
    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = torch.randint(0, cfg.vocab_size, (2, 8))

    with torch.no_grad():
        logits1 = m(x1)
        logits2 = m(x2)

    assert logits1.shape == (2, 16, cfg.vocab_size)
    # Changing tokens >= 8 must not affect logits at positions < 8
    assert torch.allclose(logits1[:, :8, :], logits2[:, :8, :], atol=1e-6, rtol=1e-5)


def test_hf_llama_logit_parity():
    transformers = pytest.importorskip("transformers")
    LlamaConfig = transformers.LlamaConfig
    LlamaForCausalLM = transformers.LlamaForCausalLM

    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=512,
        max_seq_len=64,
        num_layers=2,
        d_model=192,
        num_heads=6,
        num_kv_heads=2,
        d_ff=512,
        rope_theta=10_000.0,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
    )
    hf_cfg = LlamaConfig(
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
    )

    ours = TinyLlama(cfg).eval()
    hf = LlamaForCausalLM(hf_cfg).eval()

    # Copy weights from HF model into TinyLlama
    ours_sd = ours.state_dict()
    hf_sd = hf.state_dict()
    with torch.no_grad():
        ours_sd["embed_tokens.weight"].copy_(hf_sd["model.embed_tokens.weight"])
        ours_sd["norm.weight"].copy_(hf_sd["model.norm.weight"])
        for i in range(cfg.num_layers):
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
                ours_sd[f"layers.{i}.{name}"].copy_(hf_sd[f"model.layers.{i}.{name}"])

    input_ids = torch.randint(0, cfg.vocab_size, (2, 20))
    with torch.no_grad():
        our_logits = ours(input_ids)
        hf_logits = hf(input_ids).logits

    max_diff = (our_logits - hf_logits).abs().max().item()
    assert torch.allclose(our_logits, hf_logits, atol=1e-5, rtol=1e-4), f"max_diff={max_diff}"
