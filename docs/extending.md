# Extending `modlm`

`modlm` is designed so you can swap in new layers, build custom Transformer blocks, and assemble new model architectures without rewriting data loaders or training loops.

---

## 1. Adding a Custom MLP Variant (e.g., `SwiGLU`)

Suppose you want to add a gated LLaMA-style `SwiGLU` feed-forward layer.

### Step 1: Add the class to `src/modlm/blocks/mlp.py`

```python
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, n_embd, hidden_dim=None, dropout=0.1):
        super().__init__()
        assert n_embd > 0, "n_embd must be positive"
        hidden_dim = hidden_dim or int(8 * n_embd / 3)
        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_up = nn.Linear(n_embd, hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: (B, T, n_embd)
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.c_proj(gated))
```

> **Tip:** Naming the output projection `c_proj` means `GPT2`-style residual scaling (`if pn.endswith("c_proj.weight")`) will automatically rescale it too!

### Step 2: Export it in `src/modlm/blocks/__init__.py`

```python
from .mlp import MLP, SwiGLU
```

and add `"SwiGLU"` to `__all__`.

---

## 2. Creating a Custom Transformer Block

Subclass `BaseTransformer` in `src/modlm/blocks/transformer.py` (or a new file in `src/modlm/blocks/`) to combine `RMSNorm`, `MultiheadAttention`, and your `SwiGLU`:

```python
from modlm.blocks.attention import MultiheadAttention
from modlm.blocks.mlp import SwiGLU
from modlm.blocks.norm import RMSNorm
from modlm.blocks.transformer import BaseTransformer


class LlamaBlock(BaseTransformer):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=True):
        super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal)
        self.ln_1 = RMSNorm(n_embd)
        self.attn = MultiheadAttention(n_embd, n_head, block_size, dropout, causal=causal)
        self.ln_2 = RMSNorm(n_embd)
        self.mlp = SwiGLU(n_embd, dropout=dropout)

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
```

---

## 3. Creating a Custom Attention Variant

Subclass `BaseAttention` (`src/modlm/blocks/attention.py`) to reuse `_validate_inputs`, `_update_kv_cache`, `_prepare_attn_mask`, and `_attend` (SDPA + NaN-safe padding masks):

```python
class CustomAttention(BaseAttention):
    def __init__(self, n_embd, n_head, block_size, dropout=0.1, causal=True):
        super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal)
        # Define your custom Q/K/V projections (e.g. GQA / MQA / QK-Norm)
        ...

    def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
        self._validate_inputs(x, past_kv=past_kv, use_cache=use_cache)
        # Compute q, k, v -> (B, n_head, T, head_dim)
        # Optionally apply_rope(q, cos, sin)
        k, v, present_kv, past_len, total_len = self._update_kv_cache(k, v, past_kv, use_cache)
        attn_mask, valid_queries, use_is_causal = self._prepare_attn_mask(
            attention_mask, x.size(0), x.size(1), past_len, total_len
        )
        y = self._attend(q, k, v, attn_mask=attn_mask, valid_queries=valid_queries, use_is_causal=use_is_causal)
        ...
        return y, present_kv
```

---

## 4. Building a Custom Architecture

Create a new module in `src/modlm/architectures/` (for example `src/modlm/architectures/llama.py`), export it in `src/modlm/architectures/__init__.py`, and follow these conventions:

1. **Absolute imports only:** `from modlm.blocks import ...`
2. **Guard hot-path asserts with `_is_compiling()`:** so `torch.compile` tracing does not fail.
3. **Non-persistent static buffers:** pass `persistent=False` to `register_buffer` for precomputed tables/masks.
4. **Weight initialization & tying:**
   - Apply `_init_weights` via `self.apply(self._init_weights)`.
   - Tie `self.wte.weight = self.lm_head.weight` after `_init_weights` if using tied embeddings.
   - Rescale residual `c_proj.weight` parameters by `0.02 / math.sqrt(2 * n_layer)`.
5. **Standard `forward()` contract:** return `(logits, loss)` (or `(logits, loss, present_kvs)` when `use_cache=True`) so `generate`, `stream_generate`, `estimate_loss_causal`, and `estimate_loss_mlm` work out of the box.

---

## 5. Writing Unit Tests

Tests live under `tests/` mirroring `src/modlm/` and run offline on CPU:

```python
import torch
from modlm.blocks import SwiGLU


def test_swiglu_output_shape_and_finiteness():
    torch.manual_seed(0)
    mlp = SwiGLU(n_embd=32, dropout=0.0)
    x = torch.randn(2, 8, 32)
    out = mlp(x)
    assert out.shape == (2, 8, 32)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
```

Run the test suite with:

```bash
PYTHONPATH=src pytest -v
```

