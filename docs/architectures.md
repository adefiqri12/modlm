# Architectures Reference (`modlm.architectures`)

Model architectures compose layers from `modlm.blocks` into complete trainable models. Currently `modlm.architectures` exports `GPT2` and `Llama3`.

```python
from modlm.architectures import GPT2, Llama3
```

---

## `GPT2` (`modlm.architectures.gpt2`)

A unified GPT-2-style Transformer supporting **both**:
- **Causal Language Modeling** (`causal=True`) for autoregressive text generation.
- **Bidirectional Masked Language Modeling** (`causal=False`) for protein or masked-token pretraining.
- **Learned** (`pos_emb="learned"`) or **Rotary** (`pos_emb="rope"`) positional encodings.

![GPT-2 model diagram](images/gpt2-architecture.png)

### Constructor

```python
GPT2(
    vocab_size,
    block_size=128,
    n_layer=6,
    n_head=8,
    n_embd=256,
    dropout=0.2,
    causal=True,
    pos_emb="learned",
)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `vocab_size` | `int` | required | Vocabulary size (`> 0`). For GPU Tensor Core alignment (e.g. protein MLM), you can pad `vocab_size` up to a multiple of 8/32. |
| `block_size` | `int` | `128` | Maximum sequence / context length (`> 0`). |
| `n_layer` | `int` | `6` | Number of stacked `TransformerBlock` layers (`> 0`). |
| `n_head` | `int` | `8` | Number of attention heads (`n_embd % n_head == 0`). |
| `n_embd` | `int` | `256` | Embedding / hidden dimension. |
| `dropout` | `float` | `0.2` | Dropout probability for embeddings, attention, and MLP. |
| `causal` | `bool` | `True` | `True` for causal autoregressive attention; `False` for bidirectional MLM attention. |
| `pos_emb` | `str` | `"learned"` | Positional encoding type: `"learned"` (`LearnedPositionalEmbedding`) or `"rope"` (`RotaryEmbedding`). |

### Initialization & Weight Tying

- **Standard Init (`_init_weights`)**: All `nn.Linear` and `nn.Embedding` weights are initialized from $\mathcal{N}(0, 0.02)$; linear biases are zeroed.
- **Weight Tying**: `self.wte.weight = self.lm_head.weight` ties the input token embedding matrix and the output projection (`bias=False`) while remaining compatible with `torchinfo` and FSDP2.
- **Residual Scaling**: All parameters whose name ends with `c_proj.weight` (both `attn.c_proj` and `mlp.c_proj`) are rescaled with standard deviation $0.02 / \sqrt{2 \cdot n\_layer}$ to stabilize deep residual streams.

### Forward Signature

```python
out = model(
    idx,                    # (B, T) long tensor of token IDs
    targets=None,           # Optional (B, T) long tensor of target IDs (ignore_index=-100)
    attention_mask=None,    # Optional (B, total_len) padding mask (True = valid, False = pad)
    position_ids=None,      # Optional (B, T) explicit position indices
    past_kvs=None,          # Optional list of per-layer (k, v) tuples (causal=True only)
    use_cache=False,        # If True, returns (logits, loss, present_kvs)
    return_last_only=False, # If True (and targets is None), projects only x[:, [-1], :]
)
```

**Return Values:**
- When `use_cache=False` (default): `(logits, loss)`
- When `use_cache=True`: `(logits, loss, present_kvs)`

**Notes & Constraints:**
- `loss` is computed with `F.cross_entropy(..., ignore_index=-100)`, which works seamlessly for both next-token prediction and masked language modeling (where unmasked tokens have target `-100`).
- `return_last_only=True` cannot be combined with `targets is not None` and is intended as a fast path during autoregressive generation.
- KV caching (`past_kvs` / `use_cache=True`) is only valid when `causal=True`.

---

## `Llama3` (`modlm.architectures.llama3`)

A Llama 3-style decoder-only Transformer for causal language modeling. Composes `LlamaBlock` layers (`RMSNorm` + `LlamaGQAttention` + `SwiGLUMLP`) with rotary position embeddings. Defaults match the Llama 3 8B config.

### Constructor

```python
Llama3(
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
)
```

| Parameter | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `vocab_size` | `int` | `128256` | Vocabulary size (`> 0`). |
| `block_size` | `int` | `8192` | Maximum sequence / context length (`> 0`). |
| `n_layer` | `int` | `32` | Number of stacked `LlamaBlock` layers (`> 0`). |
| `n_head` | `int` | `32` | Number of query attention heads (`n_embd % n_head == 0`). |
| `n_kv_head` | `int` | `8` | Number of key/value heads for Grouped Query Attention (`n_head % n_kv_head == 0`). |
| `n_embd` | `int` | `4096` | Embedding / hidden dimension. |
| `dropout` | `float` | `0.0` | Dropout probability for embeddings, attention, and MLP. |
| `causal` | `bool` | `True` | Causal autoregressive attention. KV caching requires `True`. |
| `norm_eps` | `float` | `1e-5` | Epsilon for `RMSNorm` (`ln_1`, `ln_2`, `ln_f`). |
| `rope_theta` | `float` | `500000.0` | Rotary embedding base frequency (Llama 3.0 8B value; 3.1 frequency scaling is not implemented). |
| `mlp_hidden_mult` | `float` | `(8/3)*1.3` | SwiGLU hidden-dimension multiplier applied to `n_embd`. |
| `mlp_multiple_of` | `int` | `1024` | Rounds the SwiGLU hidden dimension up to a multiple of this value. |
| `tie_word_embeddings` | `bool` | `False` | When `True`, ties `wte.weight` to `lm_head.weight`. Llama 3 8B/70B keep them untied; only 3.2 1B/3B tie. |

### Initialization & Weight Tying

- **Standard Init (`_init_weights`)**: All `nn.Linear` and `nn.Embedding` weights are initialized from $\mathcal{N}(0, 0.02)$; linear biases are zeroed.
- **Weight Tying**: Optional via `tie_word_embeddings=True` (`self.wte.weight = self.lm_head.weight`).
- **Residual Scaling**: All parameters whose name ends with `o_proj.weight` or `c_proj.weight` are rescaled with standard deviation $0.02 / \sqrt{2 \cdot n\_layer}$.

### Forward Signature

```python
out = model(
    idx,                    # (B, T) long tensor of token IDs
    targets=None,           # Optional (B, T) long tensor of target IDs (ignore_index=-100)
    attention_mask=None,    # Optional (B, total_len) padding mask (True = valid, False = pad)
    position_ids=None,      # Optional (B, T) explicit position indices
    past_kvs=None,          # Optional list of per-layer (k, v) tuples (causal=True only)
    use_cache=False,        # If True, returns (logits, loss, present_kvs)
    return_last_only=False, # If True (and targets is None), projects only x[:, [-1], :]
)
```

**Return Values:**
- When `use_cache=False` (default): `(logits, loss)`
- When `use_cache=True`: `(logits, loss, present_kvs)`

**Notes & Constraints:**
- `loss` uses `F.cross_entropy(..., ignore_index=-100)` for next-token prediction.
- `return_last_only=True` cannot be combined with `targets is not None`.
- KV caching (`past_kvs` / `use_cache=True`) is only valid when `causal=True`.
- `past_kvs` must contain one `(k, v)` tuple per layer; the cached KV tensors are stored unexpanded at `(B, n_kv_head, total_len, head_dim)`.

