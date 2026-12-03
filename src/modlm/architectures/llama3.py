import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from modlm.blocks.embedding import RotaryEmbedding
from modlm.blocks.norm import RMSNorm
from modlm.blocks.transformer import LlamaBlock


class Llama3Backbone(nn.Module):
    def __init__(
        self,
        block_size=8192,
        n_layer=32,
        n_head=32,
        n_kv_head=8,
        n_embd=4096,
        dropout=0.0,
        causal=True,
        norm_eps=1e-5,
        rope_theta=500000.0,
        mlp_hidden_mult=(8 / 3) * 1.3,
        mlp_multiple_of=1024,
        final_norm=True,
    ):
        super().__init__()
        assert block_size > 0 and n_layer > 0
        assert n_head > 0 and n_kv_head > 0 and n_head % n_kv_head == 0
        assert n_embd > 0 and n_embd % n_head == 0
        self.block_size = block_size
        self.d_model = n_embd
        self.n_embd = n_embd
        self.n_layer = n_layer
        self.causal = causal
        self.head_dim = n_embd // n_head
        self.supports_mask = True
        self.supports_cache = causal

        self.rope = RotaryEmbedding(self.head_dim, block_size, base=rope_theta)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            LlamaBlock(
                n_embd,
                n_head,
                n_kv_head,
                block_size,
                dropout=dropout,
                causal=causal,
                norm_eps=norm_eps,
                mlp_hidden_mult=mlp_hidden_mult,
                mlp_multiple_of=mlp_multiple_of,
            )
            for _ in range(n_layer)
        ])
        self.ln_f = RMSNorm(n_embd, eps=norm_eps) if final_norm else nn.Identity()

    def forward(
        self,
        x,
        attention_mask=None,
        position_ids=None,
        past_kvs=None,
        use_cache=False,
    ):
        if not torch.compiler.is_compiling():
            if not self.causal:
                assert past_kvs is None and not use_cache, "KV cache is only valid when causal=True"
            if past_kvs is not None:
                assert len(past_kvs) == len(self.blocks), (
                    f"Expected past_kvs for {len(self.blocks)} layers, got {len(past_kvs)}"
                )

        B, T, _ = x.shape
        past_len = past_kvs[0][0].size(2) if past_kvs is not None else 0
        if not torch.compiler.is_compiling():
            assert T > 0, "Input sequence length must be > 0"
            assert past_len + T <= self.block_size, (
                f"Sequence length {past_len + T} exceeds block_size {self.block_size}"
            )
            if position_ids is not None:
                assert position_ids.shape == (B, T), (
                    f"Expected position_ids of shape {(B, T)}, got {tuple(position_ids.shape)}"
                )

        x = self.drop(x)
        rotary_pos_emb = self.rope(T, position_ids=position_ids, past_len=past_len)

        present_kvs = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            layer_past = past_kvs[i] if past_kvs is not None else None
            x, present_kv = block(
                x,
                attention_mask=attention_mask,
                past_kv=layer_past,
                use_cache=use_cache,
                rotary_pos_emb=rotary_pos_emb,
            )
            if use_cache:
                present_kvs.append(present_kv)

        x = self.ln_f(x)
        return (x, present_kvs) if use_cache else x


class Llama3(nn.Module):
    def __init__(
        self,
        vocab_size=128256,
        block_size=8192,
        n_layer=32,
        n_head=32,
        n_kv_head=8,
        n_embd=4096,
        dropout=0.0,
        causal=True,
        norm_eps=1e-5,
        rope_theta=500000.0,
        mlp_hidden_mult=(8 / 3) * 1.3,
        mlp_multiple_of=1024,
        tie_word_embeddings=False,
    ):
        super().__init__()
        assert vocab_size > 0 and block_size > 0 and n_layer > 0
        assert n_head > 0 and n_kv_head > 0 and n_head % n_kv_head == 0
        assert n_embd > 0 and n_embd % n_head == 0
        self.block_size = block_size
        self.causal = causal
        self.head_dim = n_embd // n_head

        self.wte = nn.Embedding(vocab_size, n_embd)
        self.backbone = Llama3Backbone(
            block_size=block_size,
            n_layer=n_layer,
            n_head=n_head,
            n_kv_head=n_kv_head,
            n_embd=n_embd,
            dropout=dropout,
            causal=causal,
            norm_eps=norm_eps,
            rope_theta=rope_theta,
            mlp_hidden_mult=mlp_hidden_mult,
            mlp_multiple_of=mlp_multiple_of,
            final_norm=True,
        )
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        self.apply(self._init_weights)

        # Llama 3 8B/70B keep wte and lm_head untied (only 3.2 1B/3B tie them)
        self.tie_word_embeddings = tie_word_embeddings
        if tie_word_embeddings:
            self.wte.weight = self.lm_head.weight

        # Scale residual projections by 1 / sqrt(2 * n_layer)
        residual_std = 0.02 / math.sqrt(2 * n_layer)
        with torch.no_grad():
            for pn, p in self.named_parameters():
                if pn.endswith("o_proj.weight") or pn.endswith("c_proj.weight"):
                    p.normal_(mean=0.0, std=residual_std)

    def __getattr__(self, name):
        if name in ("blocks", "ln_f", "drop", "rope"):
            return getattr(self.backbone, name)
        return super().__getattr__(name)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward_features(
        self,
        x,
        attention_mask=None,
        position_ids=None,
        past_kvs=None,
        use_cache=False,
    ):
        return self.backbone(
            x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_kvs=past_kvs,
            use_cache=use_cache,
        )

    def forward(
        self,
        idx,
        targets=None,
        attention_mask=None,
        position_ids=None,
        past_kvs=None,
        use_cache=False,
        return_last_only=False,
    ):
        if not torch.compiler.is_compiling():
            if targets is not None:
                assert not return_last_only, "return_last_only=True is incompatible with targets"

        x = self.wte(idx)
        out = self.forward_features(
            x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_kvs=past_kvs,
            use_cache=use_cache,
        )
        if use_cache:
            x, present_kvs = out
        else:
            x, present_kvs = out, None

        if targets is not None:
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        elif return_last_only:
            logits = self.lm_head(x[:, [-1], :])
            loss = None
        else:
            logits = self.lm_head(x)
            loss = None

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss