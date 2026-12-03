from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

from modlm.blocks.embedding import apply_rope


class BaseAttention(nn.Module, ABC):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=True, head_dim=None):
        super().__init__()
        assert n_head > 0, "n_head must be > 0"
        assert block_size > 0, "block_size must be positive"
        if head_dim is None:
            # Llama 3 path: head_dim is derived directly from n_embd // n_head
            assert n_embd % n_head == 0, "n_embd must be divisible by n_head when head_dim is None"
            head_dim = n_embd // n_head

        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = head_dim
        self.block_size = block_size
        self.attn_dropout_p = dropout
        self.causal = causal
        self.resid_dropout = nn.Dropout(dropout)

    @staticmethod
    def _causal_mask(T, past_len, total_len, device):
        q_pos = torch.arange(past_len, past_len + T, device=device)[:, None]
        k_pos = torch.arange(total_len, device=device)[None, :]
        return (k_pos <= q_pos).view(1, 1, T, total_len)

    def _validate_inputs(self, x, past_kv=None, use_cache=False):
        if not torch.compiler.is_compiling():
            if not self.causal:
                assert past_kv is None and not use_cache, "KV cache is only valid when causal=True"
            assert x.size(1) > 0, "Input sequence length must be > 0"

    def _update_kv_cache(self, k, v, past_kv=None, use_cache=False):
        past_len = 0
        if past_kv is not None:
            past_k, past_v = past_kv
            past_len = past_k.size(2)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)

        total_len = k.size(2)
        if not torch.compiler.is_compiling():
            assert total_len <= self.block_size, (
                f"Sequence length {total_len} exceeds block_size {self.block_size}"
            )

        present_kv = (k, v) if use_cache else None
        return k, v, present_kv, past_len, total_len

    def _prepare_attn_mask(self, attention_mask, B, T, past_len, total_len, device):
        attn_mask = None
        valid_queries = None
        use_is_causal = False

        if attention_mask is not None:
            if not torch.compiler.is_compiling():
                assert attention_mask.ndim == 2 and attention_mask.shape == (B, total_len), (
                    f"Expected attention_mask of shape {(B, total_len)}, got {tuple(attention_mask.shape)}"
                )
            # Padding mask: (B, 1, 1, total_len) with True for valid tokens, False for pad
            attn_mask = attention_mask[:, None, None, :].bool()
            if self.causal and T > 1:
                causal_mask = self._causal_mask(T, past_len, total_len, device)
                attn_mask = attn_mask & causal_mask

            # Ensure every query row has at least one unmasked key so backward softmax never sees 0/0 -> NaN
            valid_queries = attn_mask.any(dim=-1, keepdim=True)
            attn_mask = attn_mask | ~valid_queries
        elif self.causal and T > 1:
            if past_len == 0:
                # Standard prefill fast-path (FlashAttention / Memory-Efficient SDPA)
                use_is_causal = True
            else:
                # Multi-token chunked prefill with existing KV cache requires explicit offset mask
                attn_mask = self._causal_mask(T, past_len, total_len, device)

        return attn_mask, valid_queries, use_is_causal

    def _attend(self, q, k, v, attn_mask=None, valid_queries=None, use_is_causal=False, enable_gqa=False):
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=use_is_causal,
            enable_gqa=enable_gqa,
        )
        if valid_queries is not None:
            y = y.masked_fill(~valid_queries, 0.0)
        return y

    @abstractmethod
    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
        raise NotImplementedError


class MultiheadAttention(BaseAttention):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=True):
        super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal)
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        self.c_proj = nn.Linear(n_embd, n_embd)

    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
        self._validate_inputs(x, past_kv=past_kv, use_cache=use_cache)

        B, T, C = x.shape
        q, k, v = self.c_attn(x).split(C, dim=2)

        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, n_head, T, head_dim)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        k, v, present_kv, past_len, total_len = self._update_kv_cache(
            k, v, past_kv=past_kv, use_cache=use_cache
        )
        attn_mask, valid_queries, use_is_causal = self._prepare_attn_mask(
            attention_mask, B, T, past_len, total_len, x.device
        )
        y = self._attend(
            q, k, v, attn_mask=attn_mask, valid_queries=valid_queries, use_is_causal=use_is_causal
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, present_kv


class LlamaGQAttention(BaseAttention):
    """
    Llama 3 Grouped Query Attention (e.g., Llama-3 8B: n_embd=4096, n_head=32, n_kv_head=8, head_dim=128).
    """

    def __init__(self, n_embd, n_head, n_kv_head, block_size, dropout=0.0, causal=True):
        # [DIFFERENCE vs gpt-oss] Coupled head_dim:
        # Llama 3 always sets head_dim = n_embd // n_head (so n_head * head_dim == n_embd).
        # No separate head_dim argument is passed here.
        super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal, head_dim=None)

        assert n_kv_head > 0 and n_head % n_kv_head == 0, (
            f"n_head ({n_head}) must be divisible by n_kv_head ({n_kv_head}) > 0"
        )
        self.n_kv_head = n_kv_head
        self.n_rep = n_head // n_kv_head
        self.kv_dim = self.n_kv_head * self.head_dim

        # [DIFFERENCE vs gpt-oss] No bias terms (bias=False):
        # Llama 3 disables bias on all Q, K, V, and output linear projections.
        # (Meta/HF Llama 3 also uses 4 separate projections instead of one fused QKV layer.)
        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(n_embd, n_embd, bias=False)

        # [DIFFERENCE vs gpt-oss] No attention sinks and no sliding window:
        # Every Llama 3 layer uses full global causal attention with standard softmax.

    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
        self._validate_inputs(x, past_kv=past_kv, use_cache=use_cache)

        B, T, C = x.shape

        # Project Q with n_head heads, and K/V with fewer n_kv_head heads
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)     # (B, n_head, T, D)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, n_kv_head, T, D)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, n_kv_head, T, D)

        # Apply RoPE (Llama 3.0 8B uses rope_theta=500,000 unscaled; 3.1 scaling not implemented)
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        # Cache unexpanded KV tensors: shape (B, n_kv_head, total_len, D)
        # Note: Full global KV cache grows with every token on every layer.
        k, v, present_kv, past_len, total_len = self._update_kv_cache(
            k, v, past_kv=past_kv, use_cache=use_cache
        )

        # [DIFFERENCE vs gpt-oss] Standard full causal mask (no banded sliding window)
        attn_mask, valid_queries, use_is_causal = self._prepare_attn_mask(
            attention_mask, B, T, past_len, total_len, x.device
        )

        # [DIFFERENCE vs gpt-oss] Vanilla fused SDPA works out of the box:
        # Because Llama 3 has no learnable attention sinks, PyTorch's native
        # scaled_dot_product_attention(..., enable_gqa=True) runs FlashAttention /
        # Memory-Efficient Attention directly without materializing expanded K/V copies.
        y = self._attend(
            q,
            k,
            v,
            attn_mask=attn_mask,
            valid_queries=valid_queries,
            use_is_causal=use_is_causal,
            enable_gqa=(self.n_kv_head != self.n_head),
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.o_proj(y))
        return y, present_kv


class GptOssGroupedQueryAttention(BaseAttention):
    """
    OpenAI gpt-oss GQA (e.g., gpt-oss-20b/120b: n_embd=2880, n_head=64, n_kv_head=8,
    head_dim=64, alternating sliding_window=128 on local layers and None on global layers).
    """

    def __init__(self, n_embd, n_head, n_kv_head, head_dim, block_size,
        sliding_window=None,  # Pass 128 on local layers, None on global layers
        dropout=0.0,
        causal=True,
    ):
        # [DIFFERENCE vs Llama 3] Decoupled head_dim:
        # In gpt-oss, n_embd=2880 while n_head * head_dim = 64 * 64 = 4096.
        # Projection width (q_dim) is independent of the residual stream width (n_embd).
        super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal, head_dim=head_dim)

        assert n_kv_head > 0 and n_head % n_kv_head == 0, (
            f"n_head ({n_head}) must be divisible by n_kv_head ({n_kv_head}) > 0"
        )
        if sliding_window is not None:
            assert sliding_window > 0, "sliding_window must be positive or None"

        self.n_kv_head = n_kv_head
        self.n_rep = n_head // n_kv_head
        self.q_dim = self.n_head * self.head_dim
        self.kv_dim = self.n_kv_head * self.head_dim

        # [DIFFERENCE vs Llama 3] Alternating sliding-window attention:
        # gpt-oss alternates local sliding-window layers (window=128) with full global layers.
        self.sliding_window = sliding_window

        # [DIFFERENCE vs Llama 3] Projection biases enabled (bias=True):
        # Unlike Llama 3, gpt-oss includes learned bias terms on Q, K, V, and output projections.
        self.q_proj = nn.Linear(n_embd, self.q_dim, bias=True)
        self.k_proj = nn.Linear(n_embd, self.kv_dim, bias=True)
        self.v_proj = nn.Linear(n_embd, self.kv_dim, bias=True)
        self.o_proj = nn.Linear(self.q_dim, n_embd, bias=True)

        # [DIFFERENCE vs Llama 3] Learnable per-head attention sinks:
        # One learned scalar logit per query head, appended to the softmax denominator so a head
        # can absorb excess probability mass instead of forcing attention onto irrelevant tokens.
        self.sinks = nn.Parameter(torch.zeros(self.n_head))

    @staticmethod
    def _repeat_kv(x, n_rep):
        """Expand (B, n_kv_head, S, D) -> (B, n_head, S, D) for eager sink attention."""
        if n_rep == 1:
            return x
        B, n_kv, S, D = x.shape
        return x[:, :, None, :, :].expand(B, n_kv, n_rep, S, D).reshape(B, n_kv * n_rep, S, D)

    def _build_gpt_oss_mask(self, attention_mask, B, T, past_len, total_len, device):
        """
        Builds a boolean keep-mask (True = attend, False = mask out) supporting:
          - Causal full attention (global layers)
          - Causal banded sliding-window attention (local layers, including T == 1 decode)
          - Optional 2D padding attention_mask
        """
        mask = None

        if self.causal:
            if self.sliding_window is not None:
                # [DIFFERENCE vs Llama 3] Banded sliding window mask:
                # Must run even when T == 1 (decode) once total_len > sliding_window.
                # Uses strict `< sliding_window` so each query attends to at most
                # `sliding_window` tokens including itself (e.g., 128 tokens, not 129).
                q_pos = torch.arange(past_len, past_len + T, device=device)[:, None]
                k_pos = torch.arange(total_len, device=device)[None, :]
                dist = q_pos - k_pos
                mask = ((dist >= 0) & (dist < self.sliding_window)).view(1, 1, T, total_len)
            elif T > 1:
                # Global causal layer during prefill / chunked prefill
                mask = self._causal_mask(T, past_len, total_len, device)

        if attention_mask is not None:
            if not torch.compiler.is_compiling():
                assert attention_mask.ndim == 2 and attention_mask.shape == (B, total_len), (
                    f"Expected attention_mask of shape {(B, total_len)}, got {tuple(attention_mask.shape)}"
                )
            pad_mask = attention_mask[:, None, None, :].bool()
            mask = pad_mask if mask is None else (mask & pad_mask)

        return mask

    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
        self._validate_inputs(x, past_kv=past_kv, use_cache=use_cache)

        B, T, _ = x.shape

        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)     # (B, n_head, T, D)
        k = self.k_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, n_kv_head, T, D)
        v = self.v_proj(x).view(B, T, self.n_kv_head, self.head_dim).transpose(1, 2)  # (B, n_kv_head, T, D)

        # Apply RoPE (gpt-oss uses theta=150,000 with YaRN scaling for 128k context)
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            q = apply_rope(q, cos, sin)
            k = apply_rope(k, cos, sin)

        # Cache unexpanded KV tensors: shape (B, n_kv_head, total_len, D)
        # Note: In production inference (e.g., HF/vLLM), sliding-window layers also
        # evict tokens older than `sliding_window` from the cache to cap KV memory.
        k, v, present_kv, past_len, total_len = self._update_kv_cache(
            k, v, past_kv=past_kv, use_cache=use_cache
        )

        mask = self._build_gpt_oss_mask(attention_mask, B, T, past_len, total_len, x.device)

        # [DIFFERENCE vs Llama 3] Sink-aware attention instead of vanilla PyTorch SDPA:
        # Vanilla F.scaled_dot_product_attention cannot accept per-head sink logits.
        # Below is the exact eager math (in production, swap this block for a fused
        # sink-capable kernel like FlashAttention-3, cuDNN sink attention, or FlexAttention).
        k_exp = self._repeat_kv(k, self.n_rep)
        v_exp = self._repeat_kv(v, self.n_rep)

        scale = self.head_dim ** -0.5
        scores = torch.matmul(q, k_exp.transpose(-2, -1)) * scale  # (B, n_head, T, total_len)

        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))

        # Append the learnable sink logit as an extra column before softmax:
        # Because the sink logit is always finite, softmax is also naturally NaN-safe
        # even if all real keys in a row are masked out (all weight goes to the sink).
        sink_logits = self.sinks.to(scores.dtype).view(1, self.n_head, 1, 1).expand(B, -1, T, 1)
        combined_logits = torch.cat([scores, sink_logits], dim=-1)  # (B, n_head, T, total_len + 1)

        # Compute softmax in fp32 for stability (gpt-oss is sensitive to fp16 overflow),
        # then drop the sink probability column before multiplying by V.
        probs = F.softmax(combined_logits, dim=-1, dtype=torch.float32).to(q.dtype)
        probs = probs[..., :-1]  # (B, n_head, T, total_len)

        if self.training and self.attn_dropout_p > 0.0:
            probs = F.dropout(probs, p=self.attn_dropout_p)

        y = torch.matmul(probs, v_exp)  # (B, n_head, T, head_dim)

        # Reshape from q_dim (e.g., 4096) and project back to residual width n_embd (e.g., 2880)
        y = y.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        y = self.resid_dropout(self.o_proj(y))
        return y, present_kv