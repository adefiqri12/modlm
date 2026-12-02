# Architectures Reference (`modlm.architectures`)

Model architectures compose layers from `modlm.blocks` into complete trainable models. Currently `modlm.architectures` exports `GPT2`.

```python
from modlm.architectures import GPT2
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

