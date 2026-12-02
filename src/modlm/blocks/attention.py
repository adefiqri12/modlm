from abc import ABC, abstractmethod

import torch
import torch.nn as nn
import torch.nn.functional as F

from modlm.blocks.embedding import _is_compiling, apply_rope


class BaseAttention(nn.Module, ABC):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=True):
        super().__init__()
        assert n_head > 0 and n_embd % n_head == 0, "n_embd must be divisible by n_head > 0"
        assert block_size > 0, "block_size must be positive"
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.block_size = block_size
        self.attn_dropout_p = dropout
        self.causal = causal
        self.resid_dropout = nn.Dropout(dropout)

        if self.causal:
            # persistent=False prevents saving a static triangular matrix in checkpoints
            mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
            self.register_buffer("bias", mask.view(1, 1, block_size, block_size), persistent=False)

    def _validate_inputs(self, x, past_kv=None, use_cache=False):
        if not _is_compiling():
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
        if not _is_compiling():
            assert total_len <= self.block_size, (
                f"Sequence length {total_len} exceeds block_size {self.block_size}"
            )

        present_kv = (k, v) if use_cache else None
        return k, v, present_kv, past_len, total_len

    def _prepare_attn_mask(self, attention_mask, B, T, past_len, total_len):
        attn_mask = None
        valid_queries = None
        use_is_causal = False

        if attention_mask is not None:
            if not _is_compiling():
                assert attention_mask.ndim == 2 and attention_mask.shape == (B, total_len), (
                    f"Expected attention_mask of shape {(B, total_len)}, got {tuple(attention_mask.shape)}"
                )
            # Padding mask: (B, 1, 1, total_len) with True for valid tokens, False for pad
            attn_mask = attention_mask[:, None, None, :].bool()
            if self.causal and T > 1:
                causal_mask = self.bias[:, :, past_len : past_len + T, :total_len]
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
                attn_mask = self.bias[:, :, past_len : past_len + T, :total_len]

        return attn_mask, valid_queries, use_is_causal

    def _attend(self, q, k, v, attn_mask=None, valid_queries=None, use_is_causal=False):
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.attn_dropout_p if self.training else 0.0,
            is_causal=use_is_causal,
        )
        # Zero out outputs for rows that originally had no valid keys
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
            attention_mask, B, T, past_len, total_len
        )
        y = self._attend(
            q, k, v, attn_mask=attn_mask, valid_queries=valid_queries, use_is_causal=use_is_causal
        )

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))
        return y, present_kv

