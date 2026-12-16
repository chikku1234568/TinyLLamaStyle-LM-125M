# Tiny Llama (125M) — End-to-End LLM From Scratch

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
* **Full DPO (`HuggingFaceH4/ultrafeedback_binarized`, RTX 4090):** `800` steps (`51,262` pairs, 1 epoch, precomputed ref log-probs) in `28.9m` (`~$0.72`), raising held-out preference accuracy **`47.5% → 65.2%`**.
* **Total Cloud Compute Cost:** **`~$11.35`** across pretraining, SFT, DPO, and vLLM benchmarking.

### Pretraining & Post-Training Curves

#### Pretraining (1x H100 80GB SXM — `3,800` steps / `1.992B` tokens)
![Pretraining Dashboard](artifacts/checkpoints/training_dashboard.png)

#### Full SFT (`HuggingFaceTB/smol-smoltalk`) & DPO (`UltraFeedback`)
![SFT Dashboard](artifacts/sft/sft_dashboard.png)
![DPO Dashboard](artifacts/dpo/dpo_dashboard.png)

### Evaluation Progression: Base → SFT → DPO

![Evaluation Dashboard](artifacts/eval_dashboard.png)

| Benchmark | Base | SFT | DPO |
| :--- | ---: | ---: | ---: |
| `smol-smoltalk` Assistant PPL (`500` chats) | `12.24` | **`5.34`** | `5.38` |
| `ifeval` Instruction Strict Acc (`541` prompts) | `20.38%` | `22.30%` | **`25.06%`** |
| `ifeval` Prompt Loose Acc (`541` prompts) | `9.61%` | **`13.86%`** | **`13.86%`** |
| `truthfulqa_mc2` (`817` questions) | `42.41%` | `41.18%` | `41.18%` |
| `hellaswag` (`acc` / `acc_norm`) | `28.77%` / `31.04%` | `29.29%` / `31.28%` | `29.28%` / `31.22%` |
| `arc_easy` (`acc` / `acc_norm`) | `51.22%` / `46.30%` | `50.55%` / `46.00%` | `50.80%` / `46.21%` |
| `piqa` (`acc` / `acc_norm`) | `62.08%` / `61.75%` | `61.75%` / `60.72%` | `62.02%` / `61.26%` |

### Serving & Inference Throughput (DPO Model, `128` output tokens)

![Serving Dashboard](artifacts/serving_dashboard.png)

| Backend | Hardware | Concurrency | TTFT (p50) | ITL (mean) | Total Throughput |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **vLLM `0.35.0`** (`bf16`) | RTX 4090 (24 GB) | `1` | `7.85 ms` | `0.99 ms` | **`957.2 tok/s`** |
| **vLLM `0.35.0`** (`bf16`) | RTX 4090 (24 GB) | `16` | `20.30 ms` | `1.35 ms` | **`10,587.4 tok/s`** |
| **vLLM `0.35.0`** (`bf16`) | RTX 4090 (24 GB) | `64` | `59.61 ms` | `1.70 ms` | **`29,266.2 tok/s`** |
| **Ollama `0.40.22`** (`F16` GGUF) | RTX 3060 Laptop (6 GB) | `1` / `4` | `19.81 ms` / `801.7 ms` | `1.96 ms` | `474.0` / `483.0 tok/s` |
| **Ollama `0.40.22`** (`F16` GGUF) | Ryzen 9 5900HX (CPU) | `1` / `4` | `25.95 ms` / `4,049.5 ms` | `10.50 ms` | `93.4` / `92.9 tok/s` |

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
