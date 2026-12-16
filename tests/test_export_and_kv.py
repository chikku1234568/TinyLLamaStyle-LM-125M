import torch
from transformers import LlamaForCausalLM

from config import ModelConfig
from model.export_hf import export_to_hf, to_hf_model
from model.llama import TinyLlama


def _small_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=256,
        max_seq_len=64,
        num_layers=2,
        d_model=192,
        num_heads=6,
        num_kv_heads=2,
        d_ff=512,
    )


def test_hf_export_roundtrip_logit_parity(tmp_path):
    torch.manual_seed(7)
    model = TinyLlama(_small_cfg()).eval()
    export_dir = export_to_hf(model, tmp_path / "hf_model")

    loaded = LlamaForCausalLM.from_pretrained(export_dir).eval()
    assert loaded.config.tie_word_embeddings is True

    x = torch.randint(0, 256, (2, 12))
    with torch.no_grad():
        our_logits = model(x)
        hf_logits = loaded(x).logits

    assert torch.allclose(our_logits, hf_logits, atol=1e-5, rtol=1e-4)


def test_kv_cache_generate_matches_no_cache_and_hf():
    torch.manual_seed(11)
    model = TinyLlama(_small_cfg()).eval()
    hf_model = to_hf_model(model).eval()

    prompt = torch.randint(0, 256, (1, 6))
    max_new = 12

    # 1. Brute-force greedy reference without KV cache
    ref_ids = prompt.clone()
    with torch.no_grad():
        for _ in range(max_new):
            next_tok = model(ref_ids)[:, -1, :].argmax(dim=-1, keepdim=True)
            ref_ids = torch.cat([ref_ids, next_tok], dim=1)

    # 2. Custom KV-cache generation
    our_ids = model.generate(prompt, max_new_tokens=max_new, temperature=0.0)
    assert torch.equal(our_ids, ref_ids), f"Mismatch vs no-cache:\n{our_ids}\n{ref_ids}"

    # 3. HF generate parity
    with torch.no_grad():
        hf_ids = hf_model.generate(
            prompt,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=True,
        )
    assert torch.equal(our_ids, hf_ids), f"Mismatch vs HF generate:\n{our_ids}\n{hf_ids}"


def test_generate_zero_tokens_and_eos_stop():
    torch.manual_seed(3)
    model = TinyLlama(_small_cfg()).eval()
    prompt = torch.randint(0, 256, (1, 5))

    same = model.generate(prompt, max_new_tokens=0)
    assert torch.equal(same, prompt)

    # Pick the exact first greedy token as eos_token_id -> must stop immediately after 1 token
    first_tok = int(model(prompt)[:, -1, :].argmax(dim=-1).item())
    stopped = model.generate(prompt, max_new_tokens=10, eos_token_id=first_tok, temperature=0.0)
    assert stopped.shape == (1, 6)
    assert int(stopped[0, -1].item()) == first_tok
