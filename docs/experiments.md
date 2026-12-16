# Tiny Llama (125M) — End-to-End Build & Experiment Log

A technical experiment log tracking design choices, verified metrics, evaluation results, and cloud GPU compute spend across the full end-to-end build.

> **Companion docs:** [README](../README.md) · [Architecture Deep Dive](./architecture.md)

---

## 1. Status Overview

| Stage | Status | Key Artifact / Outcome |
| :--- | :--- | :--- |
| 1. Data Curation | Done | Cleaned FineWeb-Edu `sample-10BT` slice (`2,100,304` docs, `~10.05 GB`) |
| 2. Byte-Level BPE Tokenizer | Done | `32,768` vocab, `0/1000` HF parity mismatches (`artifacts/tokenizer.json`) |
| 3. `uint16` Shards | Done | `2.175B` train tokens (22 shards) + `9.58M` val tokens (`artifacts/shards/`) |
| 4. 125M Llama Model | Done | `125.08M` tied-weight GQA decoder (`model/llama.py`) |
| 5. H100 Pretraining | Done | `3,800` steps (`1.992B` tokens) in `1.81h` at `30.0%` MFU (`val_loss = 3.1361`) |
| 6. HF Export | Done | `LlamaForCausalLM` export + `1e-5` logit parity (`artifacts/hf_export/`) |
| 7. Custom KV Cache | Done | Exact greedy match against no-cache & `HF generate` (`tests/test_export_and_kv.py`) |
| 8a. Full SFT (`smol-smoltalk`) | Done | `1,968` steps (`63,019` chats) on RTX 4090 in `26.9m` (`~$0.49`), assistant PPL `12.28 -> 5.35` (`artifacts/hf_sft/`) |
| 8b. DPO (`UltraFeedback`) | Done | `800` steps (`51,262` pairs) on RTX 4090 in `28.9m` (`~$0.72`), implicit reward acc `47.5% -> 65.2%` (`artifacts/hf_dpo/`) |
| 9. Evals (`lm-eval`) | Base, SFT & DPO Done | Full Base → SFT → DPO comparison below (`artifacts/eval_*.json`) |
| 10. Serving & Benchmarks | Done | vLLM RTX 4090 peak **`29,266.2 tok/s`** (`c=64`, `0.99ms` warm ITL); local Ollama CPU `93.4 tok/s` / RTX 3060 `483.0 tok/s` |

---

## 2. Data, Tokenizer & Shards (Components 1–3)

### Tokenizer (`tokenizer/`)
* **Vocab size:** `32,768` (`256` byte tokens + `3` special tokens + `32,509` merges)
* **Special tokens:** `<|endoftext|>` (ID `256`), `<|im_start|>` (ID `257`), `<|im_end|>` (ID `258`)
* **Training sample:** `209,717,511` bytes (`~200 MB`) sampled from cleaned FineWeb-Edu (`train_time_sec = 66.2 s`)
* **Parity & compression (`artifacts/tokenizer_report.json`):**
  * `parity_docs_checked = 1000`, `parity_mismatches = 0`
  * Compression ratio: `4.2229` bytes/token (10-doc probe) and `4.6012` bytes/token across the full `10.05 GB` corpus
  * Throughput: Python `Tokenizer` `604.6 KB/s` vs. Rust-backed HF `tokenizers` `11.67 MB/s` (~`19.3x` faster)

### Pretraining Shards (`data/build_shards.py` → `artifacts/shards/meta.json`)
* **Corpus volume:** `2,100,304` documents (`10,051,249,851` raw bytes) tokenized in `989.4 s`
* **Format:** Flat `uint16` binary shards (`4,368,975,968` bytes total on disk), documents separated by `<|endoftext|>` (`256`)
* **Split:**
  * **Train:** `2,091,513` docs → `2,174,905,811` tokens across `22` shards (`train_000.bin`–`train_021.bin`, `100M` tokens/shard, last `74.91M`)
  * **Validation:** `8,791` docs (`val_prob = 0.004219`) → `9,582,173` tokens in `val_000.bin`

---

## 3. Architecture, Pretraining & Base Evals (Components 4–7 & 9)

### Model (`model/llama.py` & `config.py`)
* **Exact parameter count:** `125,077,824` (`~125.08M`) unique parameters
* **Geometry:** `30` layers, `d_model = 576`, `d_ff = 1536` (SwiGLU), `9` query heads / `3` KV heads (GQA, `head_dim = 64`), `context_length = 1024`, `RMSNorm` (`eps = 1e-5`), `RoPE` (`theta = 10,000`, HF half-split convention), bias-free linear projections, tied `embed_tokens` & `lm_head`.

### H100 Pretraining Run (`train.py` → `artifacts/checkpoints/`)
* **Hardware:** `1x NVIDIA H100 80GB HBM3` (RunPod Secure Cloud, `AP-IN-1`), `bf16` autocast + `torch.compile`, `25 GB` network volume (`gofyw942ck`, later deleted after local download)
* **Optimization:** `AdamW` (`betas = (0.9, 0.95)`, `weight_decay = 0.01` on `ndim >= 2` tensors only, `grad_clip = 1.0`), `global_batch = 512` sequences (`524,288` tokens/step)
* **LR Schedule:** **WSD** (`peak_lr = 3e-3`, `200` warmup steps, stable up to step `3,040`, linear decay over last `20%` (`760` steps) to `0.0` at step `3,800`)
* **Run Metrics (`artifacts/checkpoints/train_log.jsonl`):**
  * **Tokens seen:** `1,992,294,400` (`~1.992B` tokens; `~15.93` tokens/parameter)
  * **Wall-clock training time:** `6,523.2 s` (`~1.81 hours`)
  * **Throughput & utilization:** Avg `308,206.5 tok/s`, avg **`30.0%` MFU** (peaking around `~30.1%` / `~298 TFLOPS`)
  * **Loss curve:** Step 1 `train_loss = 10.5145` → Step 100 `val_loss = 6.3583` (`ppl = 577.26`) → Step 3,800 `train_loss = 3.0749`, `val_loss = 3.1361` (`ppl = 23.01` over 20 eval batches)
  * **Artifacts saved locally:** `artifacts/checkpoints/ckpt_003800.pt`, `train_log.jsonl`, `training_dashboard.png`, and `artifacts/hf_export/`

### Base Model Evaluation (`eval.py` → `artifacts/eval_base.json`)
* **Execution environment:** Local `NVIDIA GeForce RTX 3060 Laptop GPU` (`cuda:0`, `float16`, `$0` cloud cost; `use_kernels=False` on Windows)
* **Deterministic Validation (`val_000.bin`, `256` sequences = `262,144` tokens):**
  * `val_loss`: **`3.2169`**
  * `val_ppl`: **`24.95`**
* **Zero-Shot `lm-eval` Benchmarks:**

| Benchmark | `acc` | `acc_norm` | Random Baseline |
| :--- | ---: | ---: | ---: |
| `hellaswag` | 28.77% (`0.2877`) | 31.04% (`0.3104`) | 25.0% |
| `arc_easy` | 51.22% (`0.5122`) | 46.30% (`0.4630`) | 25.0% |
| `piqa` | 62.08% (`0.6208`) | 61.75% (`0.6175`) | 50.0% |

---

## 4. Post-Training (Component 8: SFT → DPO)

### Stage 8a: Full SFT on `HuggingFaceTB/smol-smoltalk` (`sft.py` → `artifacts/hf_sft/`)
* **Method & Numerics:** Full-parameter SFT from `artifacts/hf_export/` using `float32` master weights + `bf16` autocast (`AdamW`, `betas=(0.9, 0.95)`, `weight_decay=0.01`, `grad_clip=1.0`), linear warmup (`5%`) + cosine decay (`1e-4 -> 1e-5`). Kept master weights in `fp32` so small SFT gradient updates never underflow `bf16` mantissas; eliminated prompt/padding logit memory by filtering `-100` tokens before upcasting logits to `fp32`.
* **Formatting & Masking:** ChatML using `<|im_start|>` (`257`) and `<|im_end|>` (`258`), keeping complete `(context + assistant)` turn groups within `max_seq_len = 1024` and setting `labels = -100` on non-assistant tokens.
* **Hardware & Run Metrics (`artifacts/sft/sft_summary.json`):**
  * **GPU:** `1x NVIDIA GeForce RTX 4090` (`24 GB`, RunPod Secure Cloud `EU-RO-1`, `$0.89/hr`, Pod `gxdgwb9wyk6pzo`, terminated cleanly after download)
  * **Data:** `63,019` train chats / `982` val chats (`38.70M` total toks / `30.19M` assistant toks per epoch), `epochs = 2`, `global_batch_seqs = 64` (`micro_batch_size = 8`, `grad_accum = 8`), `1,968` steps (`~50k–52k tok/s`, `21.5–23.1 GB` VRAM)
  * **Wall-clock time:** `1,612.3 s` (`~26.9 min`)
  * **Assistant Validation Loss / PPL:** `2.5078` (`12.28` PPL) → **`1.6765` (`5.35` PPL)**; final train loss `1.5744`
  * **Artifacts saved locally:** `artifacts/hf_sft/` (with Jinja `chat_template` and `eos_token_id = [258, 256]`), `artifacts/sft/sft_log.jsonl`, `sft_dashboard.png`, `chat_samples.json`, `sft_summary.json`

### Base vs. SFT Evaluation Comparison (`eval.py` on local RTX 3060 `float16`)

| Metric | Base (`eval_base.json`) | SFT (`eval_sft.json`) | Delta |
| :--- | ---: | ---: | ---: |
| FineWeb-Edu `val_loss` | `3.2169` | `3.3740` | `+0.1571` |
| FineWeb-Edu `val_ppl` | `24.95` | `29.19` | `+4.24` (expected alignment shift) |
| `hellaswag` (`acc` / `acc_norm`) | `28.77%` / `31.04%` | `29.29%` / `31.28%` | **`+0.52%`** / **`+0.24%`** |
| `arc_easy` (`acc` / `acc_norm`) | `51.22%` / `46.30%` | `50.55%` / `46.00%` | `-0.67%` / `-0.30%` |
| `piqa` (`acc` / `acc_norm`) | `62.08%` / `61.75%` | `61.75%` / `60.72%` | `-0.33%` / `-1.03%` |

**Qualitative sanity check (`artifacts/sft/chat_samples.json`):** SFT cleanly learned ChatML assistant formatting, markdown code fences, and `<|im_end|>` stopping, though greedy decoding still exhibits repetition and reasoning errors (e.g., `def is_even(n): return n ** 2`) — setting up **DPO** next.

### Stage 8b: DPO on `HuggingFaceH4/ultrafeedback_binarized` (`dpo.py` → `artifacts/hf_dpo/`)
* **Method & Numerics:** Full-parameter DPO starting from `artifacts/hf_sft/` (`float32` master weights + `bf16` autocast, `beta = 0.1`, `peak_lr = 5e-6 -> 5e-7` cosine decay with `10%` warmup, `grad_clip = 1.0`). Filtered out pairs exceeding `1024` tokens so `chosen` and `rejected` stay completely intact, and precomputed frozen SFT reference log-probabilities once under `torch.inference_mode()` before policy updates (halving GPU model memory and avoiding a second live model in VRAM).
* **Hardware & Run Metrics (`artifacts/dpo/dpo_summary.json`):**
  * **GPU:** `1x NVIDIA GeForce RTX 4090` (`24 GB`, RunPod Secure Cloud `EUR-IS-2`, `$0.89/hr`, Pod `ncr427vrc0onmv`, terminated cleanly after download)
  * **Data:** `51,262` train pairs / `1,000` val pairs (`train_prefs` / `test_prefs`), `1` epoch, `global_batch_seqs = 64` (`micro_batch_size = 4` pairs = `8` sequences concatenated, `grad_accum = 16`), `800` steps, `41.06M` tokens seen (`15.9 GB` peak VRAM)
  * **Wall-clock time:** `1,733.1 s` (`~28.9 min`, including `451.0 s` reference log-prob precompute)
  * **Held-out Implicit Reward Metrics:** `val_loss`: `0.6941` → **`0.6277`**, **DPO implicit reward accuracy ($\beta(\log \pi_\theta - \log \pi_{\text{ref}})$ higher for chosen than rejected):** `47.5%` → **`65.2%`** (note: internal reward ranking vs. frozen SFT reference, not an external judge win rate), **implicit reward margin:** `-0.0013` → **`+0.2494`**
  * **Artifacts saved locally:** `artifacts/hf_dpo/`, `artifacts/dpo/dpo_log.jsonl`, `dpo_dashboard.png`, `chat_samples.json`, `dpo_summary.json`

### Base → SFT → DPO Evaluation Comparison (`eval.py` on local RTX 3060 `float16`)

| Metric | Base (`eval_base.json`) | SFT (`eval_sft.json`) | DPO (`eval_dpo.json`) |
| :--- | ---: | ---: | ---: |
| FineWeb-Edu `val_loss` | `3.2169` | `3.3740` | `3.3743` |
| FineWeb-Edu `val_ppl` | `24.95` | `29.19` | `29.20` |
| `hellaswag` (`acc` / `acc_norm`) | `28.77%` / `31.04%` | `29.29%` / `31.28%` | `29.28%` / `31.22%` |
| `arc_easy` (`acc` / `acc_norm`) | `51.22%` / `46.30%` | `50.55%` / `46.00%` | **`50.80%`** / **`46.21%`** |
| `piqa` (`acc` / `acc_norm`) | `62.08%` / `61.75%` | `61.75%` / `60.72%` | **`62.02%`** / **`61.26%`** |

### Post-Training-Specific Benchmarks (`eval_post.py` → `artifacts/eval_post.json`)

| Metric | Base | SFT | DPO | What Changed |
| :--- | ---: | ---: | ---: | :--- |
| `smol-smoltalk` Assistant `val_loss` (`500` chats) | `2.5049` | **`1.6759`** | `1.6820` | SFT learned chat style cleanly |
| `smol-smoltalk` Assistant `val_ppl` | `12.24` | **`5.34`** | `5.38` | **2.29× lower** chat perplexity |
| `UltraFeedback` Per-Token Margin (`len_norm`) | `+0.0435` | `+0.0267` | **`+0.0612`** | **2.29× higher** vs SFT |
| `UltraFeedback` Length-Norm Pref Acc (`1000` pairs) | `50.10%` | `49.20%` | **`50.70%`** | Plus **`65.2%`** DPO implicit reward accuracy (policy vs. ref) |
| `truthfulqa_mc2` (`817` Qs) | `42.41%` | `41.18%` | `41.18%` | Within ~±3.4 pt 95% CI |
| `ifeval` Prompt Strict Acc (`541` prompts) | `9.24%` | `11.09%` | **`11.83%`** | +2.59 pts (within ~±2.8 pt 95% CI) |
| `ifeval` Instruction Strict Acc | `20.38%` | `22.30%` | **`25.06%`** | **+4.68 pts** Base → DPO (SFT → DPO +2.76 pts within ~±3–4 pt 95% CI) |
| `ifeval` Prompt Loose Acc | `9.61%` | **`13.86%`** | **`13.86%`** | **+4.25 pts (+44% rel)** Base → SFT/DPO |
| `ifeval` Instruction Loose Acc | `20.74%` | `25.78%` | **`27.46%`** | **+6.72 pts (+32% rel)** Base → DPO |

### Statistical & Practical Limitations
* **Sampling noise at eval scale:** 95% binomial intervals are ~`±3–4` pts on `IFEval` (`541` prompts, `~834` instructions), ~`±0.9` pts on `HellaSwag` (`10,042` items), and ~`±2.0–2.2` pts on `ARC-Easy` / `PIQA`. Base → DPO `IFEval` improvements (`+4.68` strict / `+6.72` loose instructions) clear noise, whereas SFT → DPO (`+2.76` strict) and `±0.2` pt `HellaSwag` fluctuations are within noise.
* **Model capacity (`125M` / `2B` tokens) & greedy failure modes:** In `artifacts/bench_vllm.json`, greedy decoding emits `"Gravity is a fundamental force that acts between two objects, causing them to move in a straight line."` and loops; `artifacts/dpo/chat_samples.json` shows syntax-valid but factually wrong Python (`def is_even(n): return n ** 2`). Alignment also adds a `+4.25` FineWeb-Edu `val_ppl` tax (`24.95 → 29.20`).

---

## 5. Serving & Inference Benchmarks (Component 10)

### 5.1 Cloud GPU Serving: vLLM on `1x NVIDIA GeForce RTX 4090` (`bench_vllm.py` → `artifacts/bench_vllm.json`)
* **Engine & Flags:** `vllm 0.35.0` serving `artifacts/hf_dpo/` (`LlamaForCausalLM`, `bf16`, `--max-model-len 1024`, `--gpu-memory-utilization 0.90`, `20.79 GiB` available KV cache, loopback authenticated with `VLLM_API_KEY`).
* **Cold vs. Warm Single Request:** First request TTFT `54.85 ms` (`1.04 ms` ITL) → warm single request TTFT **`7.88 ms`** (**`0.99 ms`** ITL).
* **Concurrency Sweep (`128` max output tokens per request):**

| Concurrency | Requests | TTFT p50 | TTFT p95 | ITL (mean) | Total Output Throughput | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1` | `64` | `7.85 ms` | `8.86 ms` | `0.99 ms` | **`957.2 tok/s`** | `7.52` |
| `4` | `64` | `13.28 ms` | `17.42 ms` | `1.26 ms` | **`2,952.4 tok/s`** | `23.07` |
| `16` | `64` | `20.30 ms` | `23.01 ms` | `1.35 ms` | **`10,587.4 tok/s`** | `83.02` |
| `32` | `64` | `34.32 ms` | `41.40 ms` | `1.33 ms` | **`19,855.4 tok/s`** | `155.46` |
| `64` | `128` | `59.61 ms` | `64.43 ms` | `1.70 ms` | **`29,266.2 tok/s`** | `228.81` |

### 5.2 Local Serving: Ollama (`F16` GGUF, `tinyllama-dpo-f16.gguf`) (`bench_local.py` → `artifacts/bench_local.json`)
* **GGUF Export:** Converted `artifacts/hf_dpo/` via `llama.cpp`'s `convert_hf_to_gguf.py` (`250.2 MB` F16 GGUF, `32,509` merges, ChatML template + `<|im_end|>` stop token) and imported into Ollama `0.40.22` (`ollama create tinyllama-dpo`).

| Local Backend | Concurrency | TTFT p50 | ITL (mean) | Total Throughput | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Ollama CPU** (`Ryzen 9 5900HX`, `num_gpu=0`) | `1` | `25.95 ms` | `10.50 ms` | `93.4 tok/s` | Nearly 100 tok/s on laptop CPU |
| **Ollama CPU** (`Ryzen 9 5900HX`, `num_gpu=0`) | `4` | `4,049.48 ms` | `10.60 ms` | `92.9 tok/s` | Serialized queuing (no batching) |
| **Ollama CPU** (`Ryzen 9 5900HX`, `num_gpu=0`) | `8` | `9,210.02 ms` | `10.48 ms` | `94.0 tok/s` | Queue latency climbs linearly |
| **Ollama GPU** (`RTX 3060 Laptop`, `num_gpu=99`) | `1` | `19.81 ms` | `1.96 ms` | `474.0 tok/s` | **5.1× faster** decode than CPU |
| **Ollama GPU** (`RTX 3060 Laptop`, `num_gpu=99`) | `4` | `801.69 ms` | `1.99 ms` | `483.0 tok/s` | Default single-slot scheduling |
| **Ollama GPU** (`RTX 3060 Laptop`, `num_gpu=99`) | `8` | `1,841.36 ms` | `1.99 ms` | `482.8 tok/s` | Flat throughput vs. vLLM continuous batching |

* **Key Systems Insight:** Decode is **memory-bandwidth-bound** at `c = 1` (`~250 MB` weights streamed per token → `10.5 ms` on laptop DDR4, `1.96 ms` on RTX 3060, `0.99 ms` on RTX 4090). With vLLM's **continuous batching + PagedAttention**, streaming the `~250 MB` weights once across `64` concurrent requests scales RTX 4090 throughput **30.6×** (`957.2 → 29,266.2 tok/s`) while holding TTFT under `60 ms`.

---

## 6. RunPod Infrastructure & Cost Ledger

* **Initial Prepaid Credits:** `$15.00` (`$10.00` added + `$5.00` free credit)
* **Pretraining Spend (H100 SXM `2x1u4iw3i463gy` + 25 GB Volume `gofyw942ck` in `AP-IN-1`):** `~$10.10` total (both deleted)
* **Full SFT Spend (RTX 4090 `gxdgwb9wyk6pzo` in `EU-RO-1` at `$0.89/hr`):** **`~$0.49`** (terminated & verified `pods: []`)
* **Full DPO Spend (RTX 4090 `ncr427vrc0onmv` in `EUR-IS-2` at `$0.89/hr`):** **`~$0.72`** (terminated & verified `pods: []`)
* **vLLM Serving Benchmark Spend (RTX 4090 `x7wbikykwj5cyk` in `EU-RO-1` at `$0.89/hr`):** **`~$0.05–$0.08`** (~4 min pod lifetime; terminated & verified `pods: []`)
* **Total Spend Across Entire End-to-End Lifecycle:** **`~$11.35`** (pretraining + SFT + DPO + vLLM serving benchmark)
* **Final Remaining Balance:** **`$3.65` prepaid** (no active Pods or volumes)
