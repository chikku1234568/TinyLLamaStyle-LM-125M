# Tiny Llama (125M) — End-to-End LLM From Scratch

**125M Llama from scratch, 2B tokens, 1.8 H100-hours, ~$11 end to end, served at ~29k tok/s on a 4090.**

A complete **125M-parameter Llama-style language model** built from scratch end to end: dataset filtering/deduplication, byte-level BPE tokenizer, memory-mapped `uint16` sharding, decoder architecture, H100 pretraining (~2B tokens), HF `LlamaForCausalLM` export + custom KV-cache decoding, full-parameter **SFT** + **DPO**, evaluation suites, and **vLLM / Ollama GGUF** serving benchmarks.

> **Docs:** [Experiments & Benchmarks](./docs/experiments.md) · [Architecture & Inference Deep Dive](./docs/architecture.md)

---

## Architecture (`125.08M` Parameters)

| Component | Value |
| :--- | :--- |
| **Backbone** | 30 layers, `d_model = 576`, `d_ff = 1536` (SwiGLU), Pre-Norm `RMSNorm` (`eps = 1e-5`) |
| **Attention** | Grouped-Query Attention: `9` query heads / `3` KV heads (`head_dim = 64`), HF-parity `RoPE` (`theta = 10,000`), bias-free projections |
| **Embeddings** | `32,768` byte-level BPE vocab (`<\|endoftext\|>`, `<\|im_start\|>`, `<\|im_end\|>`), tied input/output embeddings |
| **Context Length** | `1,024` tokens |

---

## Highlights & Verified Results

* **Pretraining (1x NVIDIA H100 80GB SXM, `bf16` + `torch.compile`):** `3,800` steps (`1.992B` FineWeb-Edu tokens) in **`1.81 hours`** at **`30.0%` avg MFU** (`308.2k tok/s`), WSD schedule (`3e-3` peak LR).
* **Full SFT (`HuggingFaceTB/smol-smoltalk`, RTX 4090):** `1,968` steps (`63,019` chats, 2 epochs) in `26.9m` (`~$0.49`), dropping assistant validation perplexity from **`12.28 → 5.35`**.
* **Full DPO (`HuggingFaceH4/ultrafeedback_binarized`, RTX 4090):** `800` steps (`51,262` pairs, 1 epoch, precomputed ref log-probs) in `28.9m` (`~$0.72`), raising held-out **DPO implicit reward accuracy** **`47.5% → 65.2%`**.
* **Total Cloud Compute Cost:** **`~$11.35`** across pretraining, SFT, DPO, and vLLM benchmarking.

### Pretraining & Post-Training Curves

#### Pretraining (1x H100 80GB SXM — `3,800` steps / `1.992B` tokens)
![Pretraining Dashboard](artifacts/checkpoints/training_dashboard.png)

#### Full SFT (`HuggingFaceTB/smol-smoltalk`) & DPO (`UltraFeedback`)
![SFT Dashboard](artifacts/sft/sft_dashboard.png)
![DPO Dashboard](artifacts/dpo/dpo_dashboard.png)

### Evaluation Progression: Base → SFT → DPO

![Evaluation Dashboard](artifacts/eval_dashboard.png)

| Benchmark | Base | SFT | DPO | Base → DPO | Interpretation |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Chat Assistant PPL** (`smol-smoltalk`, ↓) | 12.24 | **5.34** | 5.38 | **-6.86 (2.28×)** | Assistant-token perplexity halves after SFT; DPO preserves chat fluency. |
| **IFEval Instruction Strict** (541 prompts / ~834 inst, ↑) | 20.38% | 22.30% | **25.06%** | **+4.68 pts (+23%)** | Verifiable formatting compliance improves Base → DPO (SFT → DPO +2.76 pts is within ~±3–4 pt sampling noise). |
| **IFEval Instruction Loose** (541 prompts / ~834 inst, ↑) | 20.74% | 25.78% | **27.46%** | **+6.72 pts (+32%)** | Clear Base → DPO gain outside the ~±3–4 pt 95% CI, driven primarily by ChatML SFT. |
| **IFEval Prompt Loose** (541 prompts, ↑) | 9.61% | **13.86%** | **13.86%** | **+4.25 pts (+44%)** | Full-prompt pass rate jumps once ChatML turns and `<\|im_end\|>` stopping are learned. |
| **UltraFeedback Per-Token Margin** (1,000 pairs, ↑) | +0.0435 | +0.0267 | **+0.0612** | **2.29× vs. SFT** | Raw per-token margin; DPO's **implicit reward accuracy** (policy vs. frozen SFT reference) rose **47.5% → 65.2%**. |
| **FineWeb-Edu Val PPL** (262k toks, ↓) | **24.95** | 29.19 | 29.20 | +4.25 | Expected "alignment tax": shifting weights toward chat style lowers raw web-prose likelihood. |
| **TruthfulQA MC2** (817 Qs, ↑) | **42.41%** | 41.18% | 41.18% | -1.23 pts | Within ~±3.4 pt 95% CI; bounded by 125M / 2B pretraining factual capacity. |
| **HellaSwag** (`acc_norm`, 10,042 Qs, ↑) | 31.04% | **31.28%** | 31.22% | +0.18 pts | Clears 25% random baseline; ±0.2 pt shift is inside the ~±0.9 pt 95% CI (zero forgetting). |
| **ARC-Easy** (`acc`, 2,376 Qs, ↑) | **51.22%** | 50.55% | 50.80% | -0.42 pts | Base science QA preserved cleanly (95% CI ~±2.0 pts). |
| **PIQA** (`acc`, 1,838 Qs, ↑) | **62.08%** | 61.75% | 62.02% | -0.06 pts | Physical intuition preserved intact across both SFT and DPO (95% CI ~±2.2 pts). |

> **Statistical Note (95% CIs):** At **IFEval** sample sizes (`541` prompts, `~834` instructions), 95% binomial intervals are roughly **±3–4 pts**, so Base → DPO gains (`+4.7` strict / `+6.7` loose instructions) are real though near the margin, whereas SFT → DPO (`+2.8` strict) falls inside sampling noise. Similarly, **HellaSwag** (`±0.9` pts over ~10k items), **ARC-Easy** (`±2.0` pts), and **PIQA** (`±2.2` pts) confirm post-training preserved base capabilities without catastrophic forgetting.

> **Metric Clarification:** DPO's **47.5% → 65.2%** figure (`dpo_summary.json`) is **implicit reward accuracy** — how often $\beta(\log \pi_\theta - \log \pi_{\text{ref}})$ scores the chosen response above the rejected one relative to the frozen SFT reference, *not* a human or LLM-judge output win rate.

### Serving & Inference Throughput (DPO Model, 128 output tokens)

![Serving Dashboard](artifacts/serving_dashboard.png)

| Backend | Hardware | Concurrency | TTFT (p50) | ITL (mean) | Output Throughput |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **vLLM 0.35.0** (`bf16`) | RTX 4090 (24 GB) | 1 | 7.85 ms | 0.99 ms | **957.2 tok/s** |
| **vLLM 0.35.0** (`bf16`) | RTX 4090 (24 GB) | 16 | 20.30 ms | 1.35 ms | **10,587.4 tok/s** |
| **vLLM 0.35.0** (`bf16`) | RTX 4090 (24 GB) | 64 | 59.61 ms | 1.70 ms | **29,266.2 tok/s** |
| **Ollama 0.40.22** (`F16` GGUF) | RTX 3060 Laptop (6 GB) | 1 / 4 | 19.81 ms / 801.7 ms | 1.96 ms | 474.0 / 483.0 tok/s |
| **Ollama 0.40.22** (`F16` GGUF) | Ryzen 9 5900HX (CPU) | 1 / 4 | 25.95 ms / 4,049.5 ms | 10.50 ms | 93.4 / 92.9 tok/s |

### Limitations & Failure Modes
* **Scale-bound factuality & greedy repetition:** At `125M` parameters and `~2B` pretraining tokens (`~16` tokens/parameter vs. multi-trillion-token small models), open-ended generation still hallucinates facts and loops under greedy decoding (`temperature = 0`). For example, in the [vLLM benchmark sample](artifacts/bench_vllm.json), `"Explain what gravity is in two simple sentences."` outputs *"Gravity is a fundamental force that acts between two objects, causing them to move in a straight line."* and repeats the clause before truncating; similarly, Python coding prompts produce plausible syntax with broken logic (`def is_even(n): return n ** 2`).
* **Alignment tax on raw pretraining distribution:** SFT and DPO shift probability mass toward conversational replies, increasing raw FineWeb-Edu validation perplexity from `24.95` to `29.20` (`+4.25`) while halving chat assistant perplexity (`12.24 → 5.38`).

---

## Repository Structure

```text
tiny-llama/
├── config.py                       # Hyperparameters, vocab/special tokens, shard paths
├── 01_data_download_and_cleanup.ipynb
├── tokenizer/                      # Byte-level BPE training, encode/decode, HF export
├── data/                           # BPE sample builder, uint16 shard writer, memmap loader
├── model/                          # TinyLlama (RMSNorm, RoPE, GQA, SwiGLU, KV cache) + HF export
├── train.py                        # Pretraining loop (AdamW, WSD/Cosine LR, bf16 AMP, MFU)
├── sft.py                          # Full SFT on smol-smoltalk (ChatML + -100 assistant masking)
├── dpo.py                          # Full DPO on UltraFeedback (precomputed frozen ref log-probs)
├── eval.py                         # Base/stage val PPL + lm-eval (HellaSwag, ARC-Easy, PIQA)
├── eval_post.py                    # Post-training evals (Chat PPL, Pref Acc, TruthfulQA, IFEval)
├── bench_vllm.py                   # Async OpenAI streaming concurrency sweep (TTFT/ITL/tok/s)
├── bench_local.py                  # Local Ollama CPU vs. GPU latency & throughput benchmark
├── plot_metrics.py                 # Pretraining telemetry dashboard generator
├── tests/                          # Unit tests (tokenizer, shards, model, KV cache, train, SFT, DPO)
├── docs/                           # Architecture deep dive and experiment/benchmark logs
└── artifacts/                      # Tracked dashboards, Modelfile & eval/benchmark JSONs (binaries ignored)
```

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Run unit tests
pytest tests/ -v

# CPU smoke tests
python train.py --smoke-test
python sft.py --smoke-test
python dpo.py --smoke-test

# Full evaluation & serving benchmarks
python eval.py --model-dir artifacts/hf_dpo --out artifacts/eval_dpo.json
python eval_post.py
python bench_local.py
```
