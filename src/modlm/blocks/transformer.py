from abc import ABC, abstractmethod

import torch.nn as nn

from modlm.blocks.attention import MultiheadAttention, LlamaGQAttention
from modlm.blocks.mlp import MLP, SwiGLUMLP
from modlm.blocks.norm import RMSNorm

class BaseTransformer(nn.Module, ABC):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=True):
        super().__init__()
        assert n_embd > 0, "n_embd must be positive"
        assert n_head > 0, "n_head must be positive"
        assert block_size > 0, "block_size must be positive"
        self.n_embd = n_embd
        self.n_head = n_head
        self.block_size = block_size
        self.dropout = dropout
        self.causal = causal

    @abstractmethod
    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
        raise NotImplementedError


class TransformerBlock(BaseTransformer):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=True):
        super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal)
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = MultiheadAttention(n_embd, n_head, block_size, dropout, causal=causal)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)

    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
        attn_out, present_kv = self.attn(
            self.ln_1(x),
            attention_mask=attention_mask,
            past_kv=past_kv,
            use_cache=use_cache,
            rotary_pos_emb=rotary_pos_emb,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv

class LlamaBlock(BaseTransformer):
    def __init__(
        self,
        n_embd,
        n_head,
        n_kv_head,
        block_size,
        dropout=0.0,
        causal=True,
        norm_eps=1e-5,
        mlp_hidden_mult=8 / 3,
        mlp_multiple_of=64,
    ):
        super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal)
        self.n_kv_head = n_kv_head
        self.ln_1 = RMSNorm(n_embd, eps=norm_eps)
        self.attn = LlamaGQAttention(
            n_embd, n_head, n_kv_head, block_size, dropout=dropout, causal=causal
        )
        self.ln_2 = RMSNorm(n_embd, eps=norm_eps)
        self.mlp = SwiGLUMLP(
            n_embd,
            dropout=dropout,
            hidden_mult=mlp_hidden_mult,
            multiple_of=mlp_multiple_of,
        )

    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
        attn_out, present_kv = self.attn(
            self.ln_1(x),
            attention_mask=attention_mask,
            past_kv=past_kv,
            use_cache=use_cache,
            rotary_pos_emb=rotary_pos_emb,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, present_kv

