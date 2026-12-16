"""Post-training evaluation suite comparing Base -> SFT -> DPO across metrics that actually move:
1. Chat Assistant Perplexity on HuggingFaceTB/smol-smoltalk (test split)
2. Preference Alignment Accuracy on HuggingFaceH4/ultrafeedback_binarized (test_prefs)
3. Verifiable Instruction Following (lm-eval `ifeval`)
4. Truthfulness (lm-eval `truthfulqa_mc2`)
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import math
from pathlib import Path

import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager
import torch
from transformers import AutoTokenizer, LlamaForCausalLM

from config import ARTIFACTS_DIR, CONTEXT_LENGTH, EOT_TOKEN
from dpo import collate_sequences, compute_sequence_logprobs, prepare_dpo_pairs
from sft import evaluate_sft, prepare_sft_examples


@torch.inference_mode()
def eval_preference_alignment(
    model: LlamaForCausalLM,
    val_pairs: list[dict],
    pad_token_id: int,
    device: str,
    amp_ctx,
    batch_size: int = 8,
) -> dict[str, float]:
    """Measure how often `log P(chosen | prompt) > log P(rejected | prompt)`."""
    model.eval()
    sum_wins = 0
    norm_wins = 0
    sum_margins: list[float] = []
    norm_margins: list[float] = []

    for start in range(0, len(val_pairs), batch_size):
        batch = val_pairs[start : start + batch_size]
        items = [(p["chosen_ids"], p["chosen_labels"]) for p in batch] + [
            (p["rejected_ids"], p["rejected_labels"]) for p in batch
        ]
        input_ids, labels, attention_mask = collate_sequences(
            items, pad_token_id=pad_token_id, max_seq_len=CONTEXT_LENGTH
        )
        input_ids = input_ids.to(device)
        labels = labels.to(device)
        attention_mask = attention_mask.to(device)
        with amp_ctx:
            logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
            logps = compute_sequence_logprobs(logits, labels).cpu()

        n = len(batch)
        valid_counts = (labels[:, 1:] != -100).sum(dim=-1).clamp(min=1).cpu().float()
        c_sum, r_sum = logps[:n], logps[n:]
        c_norm, r_norm = c_sum / valid_counts[:n], r_sum / valid_counts[n:]

        diff_sum = c_sum - r_sum
        diff_norm = c_norm - r_norm
        sum_wins += int((diff_sum > 0).sum().item())
        norm_wins += int((diff_norm > 0).sum().item())
        sum_margins.extend(diff_sum.tolist())
        norm_margins.extend(diff_norm.tolist())

    total = max(1, len(val_pairs))
    return {
        "pref_pairs": len(val_pairs),
        "pref_acc_sum": round(sum_wins / total, 4),
        "pref_acc_len_norm": round(norm_wins / total, 4),
        "avg_logp_margin_sum": round(sum(sum_margins) / total, 4),
        "avg_logp_margin_len_norm": round(sum(norm_margins) / total, 4),
    }


def run_post_evals(
    stages: list[tuple[str, Path]],
    out_path: Path,
    chat_examples: int = 500,
    pref_examples: int = 1000,
    batch_size: int = 32,
    ifeval_limit: int | None = None,
) -> dict:
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    amp_ctx = torch.amp.autocast("cuda", dtype=dtype) if device.startswith("cuda") else nullcontext()

    base_tok = AutoTokenizer.from_pretrained(stages[0][1])
    eot_id = base_tok.convert_tokens_to_ids(EOT_TOKEN)

    print(f"Preparing shared post-training eval datasets ({chat_examples} chats, {pref_examples} pref pairs)...", flush=True)
    # Prepare once with the shared 32k vocabulary so every stage sees identical inputs
    from sft import SFTConfig

    sft_eval_cfg = SFTConfig(max_seq_len=CONTEXT_LENGTH, micro_batch_size=8)
    chat_val = prepare_sft_examples(
        "HuggingFaceTB/smol-smoltalk", "test", base_tok, max_seq_len=CONTEXT_LENGTH, max_examples=chat_examples, seed=42
    )
    pref_val = prepare_dpo_pairs(
        "HuggingFaceH4/ultrafeedback_binarized", "test_prefs", base_tok, max_seq_len=CONTEXT_LENGTH, max_examples=pref_examples, seed=42
    )

    print("Indexing lm-eval TaskManager once...", flush=True)
    tm = TaskManager()

    results: dict[str, dict] = {}
    for stage_name, model_dir in stages:
        print(f"\n=== Evaluating {stage_name}: {model_dir} ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = LlamaForCausalLM.from_pretrained(model_dir, dtype=dtype, use_kernels=False).to(device).eval()

        chat_loss, chat_ppl = evaluate_sft(model, chat_val, eot_id, sft_eval_cfg, device, amp_ctx)
        pref_metrics = eval_preference_alignment(model, pref_val, eot_id, device, amp_ctx, batch_size=8)

        hflm = HFLM(pretrained=model, tokenizer=tok, batch_size=batch_size, max_length=CONTEXT_LENGTH)

        tqa_res = lm_eval.simple_evaluate(
            model=hflm,
            tasks=["truthfulqa_mc2"],
            num_fewshot=0,
            batch_size=batch_size,
            apply_chat_template=False,
            task_manager=tm,
        )["results"]["truthfulqa_mc2"]

        use_chat = bool(getattr(tok, "chat_template", None))
        ifeval_res = lm_eval.simple_evaluate(
            model=hflm,
            tasks=["ifeval"],
            num_fewshot=0,
            batch_size=batch_size,
            limit=ifeval_limit,
            apply_chat_template=use_chat,
            gen_kwargs={"max_gen_toks": 384, "do_sample": False, "temperature": 0.0},
            task_manager=tm,
        )["results"]["ifeval"]

        results[stage_name] = {
            "model_dir": str(model_dir),
            "chat_template_used_for_ifeval": use_chat,
            "chat_assistant_val_loss": round(chat_loss, 4),
            "chat_assistant_val_ppl": round(chat_ppl, 2),
            **pref_metrics,
            "truthfulqa_mc2_acc": round(float(tqa_res["acc,none"]), 4),
            "ifeval_prompt_strict": round(float(ifeval_res["prompt_level_strict_acc,none"]), 4),
            "ifeval_inst_strict": round(float(ifeval_res["inst_level_strict_acc,none"]), 4),
            "ifeval_prompt_loose": round(float(ifeval_res["prompt_level_loose_acc,none"]), 4),
            "ifeval_inst_loose": round(float(ifeval_res["inst_level_loose_acc,none"]), 4),
        }

        del hflm, model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    report = {
        "device": device,
        "dtype": "float16" if device.startswith("cuda") else "float32",
        "stages": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate post-training progression across Base -> SFT -> DPO.")
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "eval_post.json")
    parser.add_argument("--chat-examples", type=int, default=500)
    parser.add_argument("--pref-examples", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ifeval-limit", type=int, default=None)
    args = parser.parse_args()

    stages = [
        ("base", ARTIFACTS_DIR / "hf_export"),
        ("sft", ARTIFACTS_DIR / "hf_sft"),
        ("dpo", ARTIFACTS_DIR / "hf_dpo"),
    ]
    report = run_post_evals(
        stages=stages,
        out_path=args.out,
        chat_examples=args.chat_examples,
        pref_examples=args.pref_examples,
        batch_size=args.batch_size,
        ifeval_limit=args.ifeval_limit,
    )
    print(json.dumps(report, indent=2))
