# Blocks Reference (`modlm.blocks`)

All reusable neural network layers live in `src/modlm/blocks/` and are exported from `modlm.blocks`.

```python
from modlm.blocks import (
    BaseAttention,
    MultiheadAttention,
    MLP,
    RMSNorm,
    RawLayerNorm,
    LearnedPositionalEmbedding,
    RotaryEmbedding,
    apply_rope,
    BaseTransformer,
    TransformerBlock,
)
```

---

## Attention (`modlm.blocks.attention`)

### `BaseAttention(n_embd, n_head, block_size, dropout=0.1, causal=True)`

Abstract base class (`nn.Module, ABC`) that provides shared validation, KV-cache management, padding/causal mask construction, and `F.scaled_dot_product_attention` execution.

**Constructor Arguments:**
- `n_embd` (`int`): Model embedding dimension. Must be divisible by `n_head`.
- `n_head` (`int`): Number of attention heads (`head_dim = n_embd // n_head`).
- `block_size` (`int`): Maximum sequence length the model accepts. No static mask buffer is allocated.
- `dropout` (`float`, default `0.1`): Dropout probability applied to attention weights (during training) and residual projection.
- `causal` (`bool`, default `True`): When `True`, applies a causal mask. No static mask buffer is allocated; causal masks are built dynamically only when needed.

**Helper Methods for Subclasses:**
- `_validate_inputs(x, past_kv=None, use_cache=False)` — Verifies `x.size(1) > 0` and enforces `past_kv is None and not use_cache` when `causal=False` (skipped during `torch.compile` tracing via `_is_compiling()`).
- `_update_kv_cache(k, v, past_kv=None, use_cache=False)` — Concatenates `past_kv` along sequence dimension `2`, checks `total_len <= self.block_size`, and returns `(k, v, present_kv, past_len, total_len)`.
- `_prepare_attn_mask(attention_mask, B, T, past_len, total_len, device)` — Handles three regimes:
  1. `attention_mask` provided (`(B, total_len)`): combines padding mask with causal mask (if `causal=True` and `T > 1`) and guards all-masked query rows against `0/0 -> NaN` in softmax.
  2. `attention_mask is None`, `causal=True`, `T > 1`, `past_len == 0`: uses `is_causal=True` fast path (FlashAttention / Memory-Efficient SDPA).
  3. `attention_mask is None`, `causal=True`, `T > 1`, `past_len > 0`: builds an explicit `(T, total_len)` offset causal mask dynamically.
- `_attend(q, k, v, attn_mask=None, valid_queries=None, use_is_causal=False, enable_gqa=False)` — Calls `F.scaled_dot_product_attention` and zeros out outputs for query rows that had no valid keys.

### `MultiheadAttention(BaseAttention)`

Standard multi-head self-attention with fused QKV projection (`c_attn`: `n_embd -> 3 * n_embd`) and output projection (`c_proj`: `n_embd -> n_embd`).

**Forward Signature:**
```python
y, present_kv = attn(
    x,                      # (B, T, n_embd)
    attention_mask=None,    # Optional (B, total_len) bool/int mask (True = keep, False = pad)
    past_kv=None,           # Optional (past_k, past_v) each (B, n_head, past_len, head_dim)
    use_cache=False,        # If True, returns present_kv = (k, v)
    rotary_pos_emb=None,    # Optional (cos, sin) tuple from RotaryEmbedding
)
```

---

## Feed-Forward Network (`modlm.blocks.mlp`)

### `MLP(n_embd, dropout=0.1)`

Standard GPT-2 position-wise feed-forward network with `4x` hidden expansion and GELU activation:
- `c_fc`: `nn.Linear(n_embd, 4 * n_embd)`
- `c_proj`: `nn.Linear(4 * n_embd, n_embd)`
- `dropout`: `nn.Dropout(dropout)`

**Forward:** `self.dropout(self.c_proj(F.gelu(self.c_fc(x))))`

> **Tip:** To experiment with SwiGLU, GeGLU, or MoE layers, create a new class in `src/modlm/blocks/mlp.py` (see [Extending `modlm`](extending.md)).

---

## Normalization (`modlm.blocks.norm`)

### `RMSNorm(dim, eps=1e-6)`

Root Mean Square Layer Normalization (used in LLaMA-style architectures):

$$\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$

- Learnable parameter: `weight` of shape `(dim,)` initialized to ones. No bias or mean centering.

### `RawLayerNorm(dim, eps=1e-5)`

From-scratch Layer Normalization implementing mean centering and biased variance (`unbiased=False`) over the last dimension:
- Learnable parameters: `weight` (ones) and `bias` (zeros), both of shape `(dim,)`.

---

## Embeddings & Positional Encoding (`modlm.blocks.embedding`)

### `LearnedPositionalEmbedding(block_size, n_embd)`

Subclass of `nn.Embedding(block_size, n_embd)`.
- **Forward:** `forward(seq_len, position_ids=None, past_len=0)`
  - When `position_ids` is `None`, computes a 1D slice `arange(past_len, past_len + seq_len)` returning `(seq_len, n_embd)` that broadcasts over batch `B` without allocating `(B, T)` index tensors.
  - When `position_ids` `(B, T)` is provided, returns `(B, T, n_embd)`.

### `RotaryEmbedding(head_dim, block_size, base=10000.0)`

Precomputes `cos_cached` and `sin_cached` buffers of shape `(block_size, head_dim // 2)` with `persistent=False`. Buffers stay `float32` even after `.to(torch.bfloat16)` or `.to(torch.float16)`.
- Requires `head_dim > 0` and even.
- **Forward:** `forward(seq_len, position_ids=None, past_len=0)` returns `(cos, sin)` broadcastable to `(B, n_head, T, head_dim // 2)`.

### `apply_rope(x, cos, sin)`

Applies rotary position embeddings to query or key tensors `x` of shape `(B, n_head, T, head_dim)` by splitting the last dimension in half and rotating pairs.

### `_is_compiling()`

Returns `True` when running under `torch.compiler.is_compiling()` or `torch._dynamo.is_compiling()`, used to guard shape/value assertions so `torch.compile` graph tracing is not interrupted.

---

## Transformer Block (`modlm.blocks.transformer`)

### `BaseTransformer(n_embd, n_head, block_size, dropout=0.1, causal=True)`

Abstract base class (`nn.Module, ABC`) defining the standard transformer block interface:
`forward(x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None) -> (x, present_kv)`.

### `TransformerBlock(BaseTransformer)`

Pre-LN Transformer block composed of:
1. `ln_1` (`nn.LayerNorm(n_embd)`) → `attn` (`MultiheadAttention`) + residual connection
2. `ln_2` (`nn.LayerNorm(n_embd)`) → `mlp` (`MLP`) + residual connection

Returns `(x, present_kv)`.

