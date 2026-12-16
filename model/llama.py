"""125M Llama-style decoder-only Transformer (Component 4).

Core layer math and forward passes are left for Srikar to implement.
See `explanation.md` for tensor shapes, HF RoPE half-split convention, and GQA/SwiGLU details.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Preserve original dtype for output.
        input_dtype = x.dtype

        # 2. Upcast to float32 for numerical stability.
        x_float = x.to(torch.float32)

        # 3. Calculate mean squared value along hidden dimension.
        mean_square = x_float.pow(2).mean(dim=-1, keepdim=True)

        # 4. Calculate reciprocal RMS.
        rms_reciprocal = torch.rsqrt(mean_square + self.eps)

        # 5. Normalize in float32.
        normalized = x_float * rms_reciprocal

        # 6. Cast back to original dtype and apply learnable scale.
        return normalized.to(input_dtype) * self.weight



def precompute_rope_freqs(
    head_dim: int,
    max_seq_len: int,
    theta: float = 10_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) buffers of shape (max_seq_len, head_dim) in float32 (HF half-split layout)."""
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    freqs = torch.cat([freqs, freqs], dim=-1)
    return freqs.cos(), freqs.sin()

def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    pos_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply rotary embeddings to q (B, n_q, T, d_h) and k (B, n_kv, T, d_h) starting at `pos_offset`."""
    T = q.shape[-2]
    # TODO (Srikar): Update slice from `[:T]` to `[pos_offset : pos_offset + T]` so decode uses the right position!
    cos = cos[pos_offset : pos_offset + T][None, None, :, :].to(q.dtype)
    sin = sin[pos_offset : pos_offset + T][None, None, :, :].to(q.dtype)

    def rotate(x):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    q = q * cos + rotate(q) * sin
    k = k * cos.to(k.dtype) + rotate(k) * sin.to(k.dtype)

    return q, k

class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.head_dim = cfg.head_dim
        self.num_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(cfg.d_model, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.d_model, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int = 0,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin, pos_offset=pos_offset)

        if use_cache:
            if past_kv is not None:
                k = torch.cat([past_kv[0], k], dim=2)
                v = torch.cat([past_kv[1], v], dim=2)

            new_kv = (k, v)

            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=(past_kv is None), enable_gqa=True
            )
            out = out.transpose(1, 2).contiguous().view(B, T, -1)

            return self.o_proj(out), new_kv

        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, enable_gqa=True
        )
        out = out.transpose(1, 2).contiguous().view(B, T, -1)

        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.up_proj = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.down_proj = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(
        torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x)
    )


class LlamaBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pos_offset: int = 0,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        if use_cache:
            attn_out, new_kv = self.self_attn(
                self.input_layernorm(x),
                cos,
                sin,
                pos_offset=pos_offset,
                past_kv=past_kv,
                use_cache=True,
            )
            x = x + attn_out
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x, new_kv

        x = x + self.self_attn(self.input_layernorm(x), cos, sin)

        # Pre-norm MLP + residual connection
        x = x + self.mlp(self.post_attention_layernorm(x))

        return x

class TinyLlama(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([LlamaBlock(cfg) for _ in range(cfg.num_layers)])
        self.norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        cos, sin = precompute_rope_freqs(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self) -> None:
        """Standard Llama/GPT-2 init (std=0.02; residual out projections scaled by 1/sqrt(2L))."""
        res_std = 0.02 / math.sqrt(2 * self.cfg.num_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = res_std if name.endswith(("o_proj", "down_proj")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if self.cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        pos_offset: int = 0,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        x = self.embed_tokens(input_ids)

        if use_cache:
            next_key_values: list[tuple[torch.Tensor, torch.Tensor]] = []
            for idx, layer in enumerate(self.layers):
                layer_past = past_key_values[idx] if past_key_values is not None else None
                x, new_kv = layer(
                    x,
                    self.rope_cos,
                    self.rope_sin,
                    pos_offset=pos_offset,
                    past_kv=layer_past,
                    use_cache=True,
                )
                next_key_values.append(new_kv)
            x = self.norm(x)
            return self.lm_head(x), next_key_values

        for layer in self.layers:
            x = layer(x, self.rope_cos, self.rope_sin)

        x = self.norm(x)
        logits = self.lm_head(x)

        return logits

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int | None = None,
        temperature: float = 0.0,
    ) -> torch.Tensor:
    
        """Autoregressive generation with KV cache (Component 7)."""
        if max_new_tokens <= 0:
            return input_ids

        # Prefill
        logits, past_kv = self(input_ids, pos_offset=0, use_cache=True)

        generated = input_ids
        next_token = (
            logits[:, -1, :].argmax(dim=-1, keepdim=True)
            if temperature <= 0
            else torch.multinomial(
                F.softmax(logits[:, -1, :] / temperature, dim=-1), num_samples=1
            )
        )

        generated = torch.cat([generated, next_token], dim=1)
        finished = (
            next_token.squeeze(1).eq(eos_token_id)
            if eos_token_id is not None
            else torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        )

        # Decode
        for step in range(1, max_new_tokens):
            if finished.all():
                break

            logits, past_kv = self(
                next_token,
                pos_offset=input_ids.shape[1] + step - 1,
                past_key_values=past_kv,
                use_cache=True,
            )

            next_token = (
                logits[:, -1, :].argmax(dim=-1, keepdim=True)
                if temperature <= 0
                else torch.multinomial(
                    F.softmax(logits[:, -1, :] / temperature, dim=-1), num_samples=1
                )
            )

            if eos_token_id is not None:
                next_token = torch.where(
                    finished.unsqueeze(1),
                    torch.full_like(next_token, eos_token_id),
                    next_token,
                )
                finished |= next_token.squeeze(1).eq(eos_token_id)

            generated = torch.cat([generated, next_token], dim=1)

        return generated
