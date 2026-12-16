# Tiny Llama (125M) — Core Architecture Deep Dive: Pre-Training & Inference

Technical reference covering the exact mathematics, tensor shapes, memory/FLOP accounting, and implementation details for the 125M Tiny Llama decoder, pre-training loop, Hugging Face export, and KV-cache inference.

---

## 1. Model Overview & Parameter Accounting

Our model is a **125M-parameter decoder-only Transformer** following the **Llama** family (specifically adapted from **SmolLM2-135M** with a `32k` vocabulary instead of `49k`).

### Exact Configuration

| Hyperparameter | Symbol | Value | Notes |
| :--- | :--- | :--- | :--- |
| Vocabulary size | $V$ | `32,768` | Byte-level BPE + `<\|endoftext\|>`, `<|im_start|>`, `<|im_end|>` |
| Context length | $T_{\max}$ | `1,024` | Max sequence length during pretraining |
| Transformer layers | $L$ | `30` | Deep & narrow (SmolLM2-style) |
| Hidden dimension | $d_{\text{model}}$ | `576` | Residual stream width |
| Query heads | $n_q$ | `9` | $d_{\text{model}} / n_q = 64$ |
| Key/Value heads | $n_{kv}$ | `3` | Grouped-Query Attention (3 Q heads per KV head) |
| Head dimension | $d_h$ | `64` | RoPE operates on pairs inside each 64-dim head |
| FFN hidden dimension | $d_{\text{ff}}$ | `1,536` | SwiGLU ($\frac{8}{3} d_{\text{model}} = 1536$, exact multiple of 64) |
| Normalization | — | `RMSNorm` | Pre-norm, no bias |
| Position encoding | — | `RoPE` | Base $\theta = 10{,}000$ |
| Linear biases | — | `None` | All `Q/K/V/O` and FFN projections are bias-free |
| Tied embeddings | — | `Yes` | `embed_tokens.weight` and `lm_head.weight` share storage |

### Parameter Breakdown

Because all linear projections have **no bias** and input/output embeddings are **tied**, the exact parameter count is:

| Component | Tensor Shapes | Params / Layer | Total Params |
| :--- | :--- | ---: | ---: |
| **Token Embeddings** (tied w/ `lm_head`) | `(32768, 576)` | — | `18,874,368` (`18.87M`) |
| **Attention — $W_Q$** | `(576, 576)` (`9 × 64`) | `331,776` | `9,953,280` |
| **Attention — $W_K$** | `(576, 192)` (`3 × 64`) | `110,592` | `3,317,760` |
| **Attention — $W_V$** | `(576, 192)` (`3 × 64`) | `110,592` | `3,317,760` |
| **Attention — $W_O$** | `(576, 576)` | `331,776` | `9,953,280` |
| **FFN — $W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$** | `2 × (576, 1536)` + `(1536, 576)` | `2,654,208` | `79,626,240` |
| **RMSNorm (2 per layer)** | `2 × (576,)` | `1,152` | `34,560` |
| **Final RMSNorm** | `(576,)` | — | `576` |
| **Total Unique Parameters** | | **`3,540,096` / layer** | **`125,077,824` (`~125.08M`)** |

> **Why deep & narrow (`30` layers, `576` width)?** At ~125M scale, deeper networks with smaller width empirically match or beat shallower wider models (e.g., 12 layers × 768 width) on reasoning/downstream tasks while keeping per-token KV cache compact when combined with GQA.

---

## 2. Core Building Blocks & Forward Pass Trace

Every Transformer block reads from and writes back to a **residual stream** $x \in \mathbb{R}^{B \times T \times 576}$ using **Pre-Norm** ordering:

```mermaid
flowchart TD
    X["Residual Stream x: (B, T, 576)"] --> N1["RMSNorm"]
    N1 --> GQA["GQA Attention (RoPE on Q, K)"]
    GQA --> Add1(("+"))
    X --> Add1
    Add1 --> H["h: (B, T, 576)"]
    H --> N2["RMSNorm"]
    N2 --> FFN["SwiGLU FFN"]
    FFN --> Add2(("+"))
    H --> Add2
    Add2 --> Out["Next Layer x': (B, T, 576)"]
```

### 2.1 Embeddings & Tied `lm_head`
1. **Input lookup:** Token IDs `input_ids` of shape `(B, T)` index into $E \in \mathbb{R}^{32768 \times 576}$ to produce $x_0 \in \mathbb{R}^{B \times T \times 576}$.
   - *Llama vs. GPT/T5 note:* Llama does **not** scale embeddings by $\sqrt{d_{\text{model}}}$, and does **not** add learned positional embeddings here (position is injected via RoPE inside every attention layer).
2. **Output projection (`lm_head`):** After the 30th layer and final `RMSNorm`, hidden states $x_L \in \mathbb{R}^{B \times T \times 576}$ are projected to logits:
   $$\text{logits} = x_L E^\top \in \mathbb{R}^{B \times T \times 32768}$$
   - **Tying mechanics:** `lm_head.weight` references the exact same underlying tensor as `embed_tokens.weight` (no extra `18.87M` params, and gradients from both the input lookup and output projection accumulate into that single matrix).
   - **HF Export caveat:** When exporting to Hugging Face `LlamaForCausalLM`, set `tie_word_embeddings=True` in `config.json`. Keep track of whether `safetensors` complains about shared memory tensors (`model.embed_tokens.weight` and `lm_head.weight` sharing storage) — HF's `save_pretrained` handles tied weights cleanly when configured via `tie_word_embeddings=True`.

### 2.2 `RMSNorm` (Root Mean Square Layer Normalization)
Instead of centering by the mean (LayerNorm), `RMSNorm` only normalizes by the root mean square of the activations along the last dimension ($d = 576$), then applies a learned per-channel gain $\gamma \in \mathbb{R}^{576}$:

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d} \sum_{i=1}^d x_i^2 + \varepsilon}} \odot \gamma$$

- **Why Pre-Norm?** Keeping the main path `x + f(RMSNorm(x))` untouched means gradients flow straight through the residual highway during backward propagation without passing through normalization Jacobians, stabilizing training at higher learning rates (`3e-3`) without long warmup.
- **Numerical stability rule (`bf16`):** Always upcast `x` to `float32` before squaring and computing `rsqrt`, then cast back to `bf16` before multiplying or passing to the linear layers. In `bf16` (only 7 mantissa bits), summing squares across 576 elements risks precision loss or overflow/underflow.
- **Check against HF:** `LlamaRMSNorm` typically uses `eps = 1e-5` (verify your config matches the HF `LlamaConfig` value you export with, e.g., `rms_norm_eps=1e-5` or `1e-6`, because mismatched `eps` will break your `1e-4` / `1e-5` logit parity test).

### 2.3 Rotary Position Embeddings (`RoPE`)
RoPE encodes **relative** token distance directly into $Q$ and $K$ without adding anything to $V$ or the residual stream.

For head dimension $d_h = 64$, RoPE treats the 64 channels as $32$ 2D pairs with geometric frequencies:
$$\theta_i = 10000^{-2i / d_h}, \quad i \in \{0, 1, \dots, 31\}$$

At sequence position $m \in \{0, \dots, T-1\}$, each 2D pair $(u_0, u_1)$ is rotated by angle $m \theta_i$:
$$\begin{pmatrix} u_0' \\ u_1' \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} u_0 \\ u_1 \end{pmatrix}$$

Because rotation matrices satisfy $R(m)^\top R(n) = R(n - m)$, the dot product $(R(m) q_m)^\top (R(n) k_n) = q_m^\top R(n - m) k_n$ depends **strictly on the relative offset $(n - m)$** and the content vectors.

> **Critical Implementation Warning (HF Parity):**
> There are two mathematically equivalent pairing conventions for RoPE:
> 1. **Interleaved pairs** `(0,1), (2,3), ..., (62,63)` (used in RoFormer / some CS336 descriptions).
> 2. **Half-split pairs** `(0, 32), (1, 33), ..., (31, 63)` (`rotate_half` used in **Hugging Face `LlamaForCausalLM`**).
>
> **If you permute weights or compare directly against HF `LlamaForCausalLM` without accounting for this, your logits will not match.** Either implement the HF half-split convention directly (`[x1, x2] -> [-x2, x1]`) or permute `W_Q` / `W_K` rows during export. Implementing HF's half-split convention directly avoids weight-permutation headaches at export time.

Also compute `cos` and `sin` in `float32` (precomputed once up to $T_{\max} = 1024$ as non-persistent or registered buffers), then apply to `q, k` (either in `float32` and cast back, or cast `cos/sin` to `bf16`—HF casts `cos/sin` to `q.dtype` in standard eager/SDPA).

### 2.4 Grouped-Query Attention (GQA: `9` Q heads, `3` KV heads)
Standard Multi-Head Attention (MHA) uses 9 K heads and 9 V heads; Multi-Query Attention (MQA) uses 1 K and 1 V head. **GQA (`9:3`)** sits in between:

1. **Projections** (from normalized hidden state $\tilde{x}$ of shape `(B, T, 576)`):
   - $Q = \tilde{x} W_Q \to \text{reshape/transpose} \to (B, 9, T, 64)$
   - $K = \tilde{x} W_K \to \text{reshape/transpose} \to (B, 3, T, 64)$
   - $V = \tilde{x} W_V \to \text{reshape/transpose} \to (B, 3, T, 64)$
2. **Apply RoPE** to $Q$ and $K$ (not $V$) at positions `pos`.
3. **Group mapping (`3` Q heads per KV head):**
   - Conceptually, Q heads `{0, 1, 2}` attend using KV head `0`; `{3, 4, 5}` use KV head `1`; `{6, 7, 8}` use KV head `2`.
   - **Option A (`repeat_interleave` / `expand`):** Expand `(B, 3, T, 64)` $\to$ `(B, 3, 3, T, 64)` $\to$ `(B, 9, T, 64)`. Note: `expand` + `reshape` is zero-copy only if contiguous, whereas `torch.nn.functional.scaled_dot_product_attention(..., enable_gqa=True)` (PyTorch $\ge 2.5$) handles GQA **natively without materializing the 3× repeated KV tensors** in HBM.
4. **Scaled Dot-Product Attention:**
   $$\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{Q K^\top}{\sqrt{64}} + M_{\text{causal}}\right) V$$
   - Attention logits are computed in `float32` (or via FlashAttention/SDPA kernel which accumulates in `float32` internally) to avoid softmax overflow/underflow.
5. **Merge heads & output projection:**
   - Transpose `(B, 9, T, 64)` $\to$ `(B, T, 9, 64)` $\to$ reshape `(B, T, 576)`, then multiply by $W_O \in \mathbb{R}^{576 \times 576}$.

### 2.5 SwiGLU Feed-Forward Network
Instead of a 2-layer `GELU` MLP (`576 -> 2304 -> 576`), Llama uses a **gated linear unit with SiLU (Swish)**:

$$\text{SwiGLU}(\tilde{x}) = \big(\text{SiLU}(\tilde{x} W_{\text{gate}}) \odot (\tilde{x} W_{\text{up}})\big) W_{\text{down}}$$

where $\text{SiLU}(z) = z \cdot \sigma(z)$ and $\odot$ is element-wise multiplication.

- **Why `1536` instead of `2304` (`4 × 576`)?**
  Because SwiGLU has **three** weight matrices (`gate`, `up`, `down`) instead of two (`up`, `down`). Setting $d_{\text{ff}} = \frac{2}{3} \cdot (4 d_{\text{model}}) = \frac{8}{3} \times 576 = 1536$ gives $3 \times 576 \times 1536 = 2.65\text{M}$ params/layer—identical to a standard `2 × 576 × 2304` MLP—while consistently yielding lower perplexity.

---

## 3. Pre-Training Mode: Parallel Processing, Memory & Numerics

During pre-training, the model sees **fixed packed sequences** of length $T = 1024$ sampled from `uint16` shards (documents concatenated with `<|endoftext|>`).

### 3.1 Teacher Forcing & Loss Computation
Given a sequence slice of length $T + 1 = 1025$ tokens $(t_0, t_1, \dots, t_{1024})$:
- **Inputs:** $x = (t_0, \dots, t_{1023})$ of shape `(B, 1024)`
- **Targets:** $y = (t_1, \dots, t_{1024})$ of shape `(B, 1024)`

All `1024` next-token predictions are computed **in one parallel forward pass**:
1. RoPE positions are simply `0, 1, ..., 1023`.
2. Causal mask $M_{\text{causal}}$ has `0` on/below the main diagonal ($i \ge j$) and $-\infty$ above ($i < j$), preventing token $i$ from seeing future tokens $j > i$.
3. **Cross-Entropy Loss:** Flatten `logits` to `(B * 1024, 32768)` and `targets` to `(B * 1024,)` in `float32` (never `bf16` for log-sum-exp over `32,768` classes).
   - *Document boundary note:* In standard pretraining with `<|endoftext|>` packed documents, you either let attention cross document boundaries (simple, standard in nanoGPT / baseline CS336 A1) or mask across `<|endoftext|>` if implementing document-level attention masking. Keep train and val consistent!

### 3.2 FLOPs & Compute Accounting
How do we compute `≈ 9.6e8 FLOPs/token` for this 125M model?
1. **Linear matmul FLOPs (the `$6N$` rule):**
   - Forward pass: each weight parameter participates in 1 multiply-add ($2$ FLOPs): $\approx 2 N$ FLOPs/token.
   - Backward pass: computes gradients w.r.t. activations ($\approx 2 N$) and w.r.t. weights ($\approx 2 N$): $\approx 4 N$ FLOPs/token.
   - Total linear FLOPs $\approx 6 N = 6 \times 125.08\text{M} \approx 7.50 \times 10^8$ FLOPs/token. *(Note: `embed_tokens` lookup is negligible indexing, while `lm_head` is a full matmul using those same weights, so counting $N = 125.08\text{M}$ accurately includes `lm_head`.)*
2. **Attention $QK^\top$ and $AV$ FLOPs:**
   - Across $L = 30$ layers at context $T = 1024$ and $d_{\text{model}} = 576$, non-causal full-matrix accounting gives $12 L T d_{\text{model}} = 12 \times 30 \times 1024 \times 576 \approx 2.12 \times 10^8$ FLOPs/token (or half that if halving for causal triangular symmetry).
   - Sum: $7.50 \times 10^8 + 2.12 \times 10^8 \approx 9.62 \times 10^8$ FLOPs/token.
3. **Across `2B` tokens:** $2 \times 10^9 \times 9.6 \times 10^8 \approx 1.92 \times 10^{18}$ FLOPs. On an H100 (`~989` TFLOPS `bf16` peak) at `25%` MFU (`~247` effective TFLOPS), $1.92 \times 10^{18} / (2.47 \times 10^{14}) \approx 7{,}770\text{ s} \approx 2.16\text{ hours}$.

### 3.3 Memory Anatomy (Static State vs. Activations)
For $N = 125.08\text{M}$ parameters in **mixed-precision `bf16` training with AdamW**:

- **Static Memory (~`2.0 GB` total):**
  - `fp32` master weights: $4N \approx 500\text{ MB}$
  - `bf16` weights (if cast per forward or stored alongside) / `bf16` or `fp32` gradients: $2N\text{–}4N$ ($250\text{–}500\text{ MB}$)
  - AdamW first & second moments (`m`, `v` in `fp32`): $8N \approx 1{,}001\text{ MB}$
- **Activation Memory (scales with $B_{\text{micro}} \times T \times L$):**
  - Every layer stores intermediate tensors needed for the backward pass: `RMSNorm` inputs, `Q/K/V`, attention scores (unless using FlashAttention / SDPA, which **recomputes** $QK^\top$ in SRAM during backward instead of storing `(B, 9, 1024, 1024)`!), `SwiGLU` `gate` & `up` pre-activations (`(B, 1024, 1536)` each), and `lm_head` logits (`(B, 1024, 32768)` in `fp32`, which alone is `134 MB` per sequence in a batch!).
  - **Takeaway:** Using `F.scaled_dot_product_attention` (which dispatches to FlashAttention on H100) and tuning `B_micro` via a throughput benchmark keeps activation memory well inside 80 GB H100 VRAM while hitting our target global batch of `512` sequences (`524,288` tokens/step) via **gradient accumulation**:
    $$\text{grad\_accum\_steps} = \frac{512}{B_{\text{micro}}}$$
    Divide loss by `grad_accum_steps` before `.backward()`, clip global gradient norm to `1.0` **after** all accumulation micro-steps finish and **right before** `optimizer.step()`.

### 3.4 Optimizer & WSD Schedule Nuances
- **Weight decay (`0.01`) parameter groups:** Apply weight decay **only** to 2D weight matrices (`W_Q, W_K, W_V, W_O, W_gate, W_up, W_down`, and optionally check whether `embed_tokens` is decayed—in CS336/SmolLM2, 1D `RMSNorm` gains `γ` are always excluded with `weight_decay=0.0`).
- **WSD (Warmup–Stable–Decay):**
  - Steps `0 .. 200`: Linear warmup $0 \to 3 \times 10^{-3}$.
  - Steps `200 .. ~3,040`: Stable at $3 \times 10^{-3}$ (allows checkpoint continuation without committing to a fixed total horizon early).
  - Final `20%` (`~3,040 .. ~3,800`): Linear decay $3 \times 10^{-3} \to 0$ (or small min LR).

---

## 4. Inference Mode: Prefill, Decode & KV-Cache Mechanics

In pre-training, all `T` tokens are known up front. In **autoregressive inference**, token $t+1$ cannot be computed until token $t$ is sampled.

### 4.1 Why KV Caching Changes Complexity
Without a KV cache, generating $T$ tokens recomputes $K$ and $V$ for all previous tokens at every step:
- Step $t$ costs $O(t^2)$ attention + $O(t)$ projections $\implies$ generating $T$ tokens costs **$O(T^3)$** overall.

With a **KV cache**, $K$ and $V$ for past tokens `0 .. t-1` depend *only* on those past tokens (thanks to causal masking and RoPE's absolute-position rotation before caching). So we compute `k_t, v_t` **once** when token $t$ is first processed, store them, and never recompute them again:
- Each decode step computes projections/FFN for **1 token** ($O(1)$) and attends over $t$ cached vectors ($O(t)$) $\implies$ **$O(T^2)$** overall across $T$ generated tokens.

### 4.2 The Two Regimes: Prefill vs. Decode

```mermaid
flowchart LR
    subgraph Prefill["1. Prefill (Prompt of T_p tokens)"]
        P_in["(B, T_p) IDs"] --> P_fwd["Parallel Forward\npos = 0 .. T_p-1\nCausal Mask"]
        P_fwd --> P_kv["Write K, V -> Cache[:, :, 0:T_p, :]"]
        P_fwd --> P_log["Logits[:, -1, :] -> Sample Token T_p"]
    end

    subgraph Decode["2. Decode Loop (1 token per step, t = T_p ..)"]
        D_in["(B, 1) ID"] --> D_fwd["Single-Token Forward\npos = t (RoPE offset!)"]
        D_fwd --> D_app["Append k_t, v_t -> Cache[:, :, t:t+1, :]"]
        D_app --> D_attn["Q_t (B, 9, 1, 64) x K_cache^T (B, 3, t+1, 64)\nNo causal mask needed for B=1!"]
        D_attn --> D_log["Logits[:, 0, :] -> Sample Next Token"]
        D_log --> D_in
    end

    P_log --> D_in
```

#### Regime 1: Prefill (Compute-Bound)
- **Input:** Prompt tokens of shape `(B, T_p)` (e.g., `T_p = 256`).
- **Behavior:** Identical to a training forward pass (parallel matrix-matrix multiplies `GEMM`, causal mask enabled, RoPE positions `0 .. T_p - 1`), **except**:
  1. No backward graph (`torch.inference_mode()`).
  2. Each layer writes its post-RoPE `K` and `V` tensors of shape `(B, 3, T_p, 64)` into the KV cache.
  3. You only need logits for the **last** token `x_L[:, -1:, :] @ E.T` (skipping the `lm_head` projection on tokens `0 .. T_p - 2` saves significant work!).
- **Bottleneck:** **Compute-bound** (high arithmetic intensity—tensor cores are well utilized). Governs **TTFT (Time To First Token)**.

#### Regime 2: Decode (Memory-Bandwidth-Bound)
- **Input:** Only the single newly sampled token of shape `(B, 1)` at current position offset `pos = T_p, T_p + 1, ...`
- **Step-by-step inside layer $\ell$:**
  1. `RMSNorm` on `(B, 1, 576)`.
  2. Project `q_t` `(B, 9, 1, 64)`, `k_t` `(B, 3, 1, 64)`, `v_t` `(B, 3, 1, 64)`.
  3. **Apply RoPE at position `pos`!** (A very common bug is applying RoPE at index `0` instead of `pos`, which corrupts generation immediately after prefill.)
  4. **Cache update:** Insert `k_t, v_t` into the cache at slot `pos`. Read back `K_all, V_all` of shape `(B, 3, pos + 1, 64)`.
  5. **GQA attention:** Repeat/broadcast `K_all, V_all` across the 3 query heads per group (`(B, 3, pos + 1, 64)` $\to$ `(B, 9, pos + 1, 64)`), compute `q_t @ K_all^T / sqrt(64)` of shape `(B, 9, 1, pos + 1)`.
     - *Masking during decode:* Because there is only 1 query token at the latest position `pos` and all keys in `0 .. pos` are past/current tokens, **no causal mask is needed** (unless batching sequences of unequal lengths with left-padding, where a padding mask is still required).
  6. `W_O`, residual add, `RMSNorm`, `SwiGLU` on `(B, 1, 576)`, residual add.
- **Bottleneck:** **Memory-bandwidth-bound**!
  - At `B = 1`, every linear layer multiplies a `(1, 576)` vector by a `576 × 1536` matrix: it reads `~1.77 MB` of weights from VRAM just to perform ~`1.77M` FLOPs (**arithmetic intensity ≈ 1 FLOP/byte**, compared to H100's ~300 FLOPs/byte ridge point).
  - Thus, **Inter-Token Latency (ITL)** is governed almost entirely by **how fast the GPU streams model weights + KV cache from HBM** (`~250 MB` of weights in `bf16` + cache per token). That is why batching multiple requests in **vLLM** dramatically increases throughput until compute catches up!

### 4.3 Exact KV-Cache Sizing for Our Model
Per token stored in `bf16` (`2` bytes):
$$\text{KV bytes / token} = \underbrace{2}_{\text{K and V}} \times \underbrace{30}_{\text{layers}} \times \underbrace{3}_{\text{KV heads}} \times \underbrace{64}_{\text{head dim}} \times \underbrace{2\text{ B}}_{\text{bf16}} = 23{,}040\text{ B} = \mathbf{22.5\text{ KiB / token}}$$

- **At full context `T = 1024`:** $1024 \times 22.5\text{ KiB} = \mathbf{22.5\text{ MiB}}$ per sequence.
- **GQA savings:** With full MHA (`9` KV heads), it would be `67.5 KiB/token` (`67.5 MiB` at `T = 1024`)—GQA cuts KV memory and KV bandwidth by **3×**.
- **At `B = 64` concurrent sequences in vLLM:** `64 × 22.5 MiB ≈ 1.44 GiB` total KV cache (leaving plenty of room on an L40S/4090 alongside the `~250 MB` `bf16` weights).

### 4.4 Designing Your Own KV Cache (Component 7) vs. vLLM (Component 10)

| Aspect | Naive `torch.cat` Cache | Pre-allocated Static Cache (Recommended for Component 7) | vLLM `PagedAttention` (Component 10) |
| :--- | :--- | :--- | :--- |
| **Allocation** | Reallocates `(B, 3, t+1, 64)` every step | Allocates `(L, 2, B, 3, T_max, 64)` once; slices `[:pos+1]` | Allocates fixed-size physical KV blocks (e.g., 16 tokens/block) via a block table |
| **Speed / Fragmentation** | $O(T^2)$ memory copies; fragments allocator | Zero copies per step; `torch.compile`-friendly | Near-zero internal fragmentation; enables **prefix sharing** & **continuous batching** |
| **Verification vs. `HF generate`** | Easy | Easy (write `k_t, v_t` at `pos`, attend over `0..pos`) | Tested via server parity + TTFT / ITL / throughput benchmarks |

### 4.5 Checklist for Matching `HF generate` (Component 7)
When verifying your custom KV-cache generator against `HF LlamaForCausalLM.generate(..., do_sample=False)`:
1. **Greedy decoding (`argmax`):** Use greedy decoding first so sampling RNG differences don't mask subtle numerical bugs.
2. **Verify prefill vs. decode equivalence:** Test that running your model **without** a KV cache on `prompt + generated[:k]` produces the exact same next-token logits (within `bf16`/`fp32` tolerance) as running **with** the KV cache up to step `k`.
3. **Check `pos` indexing:** During decode step `i` after a prompt of length `T_p`, the single token's RoPE position must be `T_p + i` (0-indexed), and attention must read cache indices `0 .. T_p + i` inclusive.
4. **Check `eos_token_id`:** Ensure stopping behavior matches `<|endoftext|>` / `<|im_end|>` config.

---

## 5. Pre-Training vs. Inference Cheat Sheet

| Dimension | Pre-Training | Inference — Prefill | Inference — Decode |
| :--- | :--- | :--- | :--- |
| **Input shape** | `(B_micro, 1024)` | `(B, T_p)` | `(B, 1)` |
| **RoPE positions** | `0 .. 1023` | `0 .. T_p - 1` | Scalar/offset `pos = T_p + step` |
| **Attention mask** | Causal lower-triangular | Causal lower-triangular | None needed (for unpadded `B=1`); padding mask if batched |
| **KV cache** | Disabled (activations kept for bwd) | Writes initial `0 .. T_p - 1` | Reads `0 .. pos`, writes slot `pos` |
| **`lm_head` computed on** | All `1024` positions | Last position `[:, -1:, :]` only | The `1` position |
| **Precision** | `bf16` fwd/bwd + `fp32` master/AdamW/loss | `bf16` (with `fp32` RMSNorm) | `bf16` (with `fp32` RMSNorm) |
| **Hardware bottleneck** | **Compute-bound** (Tensor Cores / MFU) | **Compute-bound** (governs TTFT) | **Memory-bandwidth-bound** (governs ITL) |
