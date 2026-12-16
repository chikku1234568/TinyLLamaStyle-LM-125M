import json
from types import SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from sft import (
    SFTConfig,
    collate_sft_batch,
    compute_masked_sft_loss,
    export_sft_hf,
    format_and_tokenize_chat,
    get_cosine_lr,
)
from config import HF_TOKENIZER_PATH


@pytest.fixture(scope="module")
def tok():
    from tokenizers import Tokenizer as HFTokenizer
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(tokenizer_file=str(HF_TOKENIZER_PATH))


def test_chatml_assistant_only_masking(tok):
    messages = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Say hello"},
        {"role": "assistant", "content": "Hello there!"},
    ]
    item = format_and_tokenize_chat(messages, tok, max_seq_len=256)
    assert item is not None
    ids, labels = item["input_ids"], item["labels"]
    assert len(ids) == len(labels)

    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    # Supervised region should decode strictly to the assistant body + <|im_end|>
    sup_ids = [i for i, l in zip(ids, labels) if l != -100]
    assert sup_ids == [l for l in labels if l != -100]
    assert sup_ids[-1] == im_end_id
    decoded_sup = tok.decode(sup_ids, skip_special_tokens=False)
    assert decoded_sup == "Hello there!<|im_end|>"


def test_multiturn_truncation_preserves_complete_turn(tok):
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello! How can I help today?"},
        {"role": "user", "content": "Explain quantum computing in great detail " * 30},
        {"role": "assistant", "content": "Quantum computing uses qubits " * 30},
    ]
    item = format_and_tokenize_chat(messages, tok, max_seq_len=64)
    assert item is not None
    decoded = tok.decode(item["input_ids"], skip_special_tokens=False)
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    # Second turn does not fit in 64 tokens, so it stops cleanly after first turn's <|im_end|>\n
    assert item["input_ids"][-2] == im_end_id
    assert "Quantum computing" not in decoded


def test_single_long_turn_fallback_slices(tok):
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "word " * 100},
    ]
    item = format_and_tokenize_chat(messages, tok, max_seq_len=40)
    assert item is not None
    assert len(item["input_ids"]) == 40
    assert sum(1 for l in item["labels"][1:] if l != -100) >= 4


def test_collate_and_masked_loss_ignores_padding():
    b = [
        {"input_ids": [10, 11, 12, 13], "labels": [-100, -100, 12, 13]},
        {"input_ids": [20, 21, 22, 23, 24, 25], "labels": [-100, 21, 22, -100, 24, 25]},
    ]
    input_ids, labels, mask = collate_sft_batch(b, pad_token_id=256, max_seq_len=16, pad_to_multiple_of=8)
    assert input_ids.shape == (2, 8)
    assert labels.shape == (2, 8)
    assert mask.shape == (2, 8)
    assert (input_ids[0, 4:] == 256).all()
    assert (labels[0, 4:] == -100).all()
    assert (mask[0, :4] == 1).all() and (mask[0, 4:] == 0).all()

    logits = torch.randn(2, 8, 300, requires_grad=True)
    loss, valid = compute_masked_sft_loss(logits, labels, reduction="mean")
    assert valid == 6  # [12, 13] + [21, 22, 24, 25]
    loss.backward()
    assert logits.grad is not None


def test_cosine_lr_bounds():
    cfg = SFTConfig(peak_lr=1e-4, min_lr_ratio=0.1, warmup_frac=0.1)
    assert pytest.approx(get_cosine_lr(0, 100, cfg)) == 1e-5
    assert pytest.approx(get_cosine_lr(9, 100, cfg)) == 1e-4
    assert pytest.approx(get_cosine_lr(99, 100, cfg)) == 1e-5


def test_export_sft_hf_chat_template_and_reload(tmp_path, tok):
    cfg = LlamaConfig(
        vocab_size=tok.vocab_size if hasattr(tok, "vocab_size") else 32768,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(cfg).eval()
    eot_id = tok.convert_tokens_to_ids("<|endoftext|>")
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    out_dir = export_sft_hf(model, tok, tmp_path / "hf_sft", eot_id=eot_id, im_end_id=im_end_id)

    reloaded_tok = AutoTokenizer.from_pretrained(out_dir)
    rendered = reloaded_tok.apply_chat_template(
        [{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True
    )
    assert rendered == "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"

    reloaded_model = LlamaForCausalLM.from_pretrained(out_dir, use_kernels=False).eval()
    assert reloaded_model.config.tie_word_embeddings is True
    assert reloaded_model.generation_config.eos_token_id == [im_end_id, eot_id]
