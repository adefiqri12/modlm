# `modlm`

**A clean, modular, from-scratch PyTorch framework for building Language Models (LLMs) and Protein Language Models (pLMs).**

`modlm` stands for "modular language models" — the name reflects its design: reusable pieces that compose into language models.

`modlm` separates reusable Transformer building blocks (`blocks/`) from full model architectures (`architectures/`), tokenizers & loaders (`data/`), and training/evaluation utilities (`training/`). Every layer is readable, hackable, and ready to mix and match—whether you are training a causal GPT-2 on text, pretraining a bidirectional masked language model on protein sequences, or prototyping your own Transformer variants.

---

## Features

- **Modular Building Blocks:** `MultiheadAttention` (with `F.scaled_dot_product_attention` + KV caching), `MLP`, `RMSNorm`, `RawLayerNorm`, `RotaryEmbedding` (RoPE), `LearnedPositionalEmbedding`, and `TransformerBlock`.
- **Dual-Mode `GPT2` Architecture:** Supports both **causal** autoregressive LM (`causal=True`) and **bidirectional** Masked LM (`causal=False`), with either `"learned"` or `"rope"` positional embeddings and weight tying.
- **Built-in Tokenizers & Loaders:**
  - `ByteBPE` (pure-Python byte-level BPE with GPT-2/GPT-4 regex patterns).
  - `ProteinTokenizer` + `FastProteinMLMLoader` (CSR `uint8` packing, length-bucketed batching, and 80/10/10 BERT/ESM masking).
- **From-Scratch Training Stack:** `RawAdamW`, cosine warmup `get_lr`, KV-cached `stream_generate`, Bits-Per-Byte (`compute_bpb`), and strict reproducibility (`set_seed_strict`).

---

## Requirements

| Dependency | Minimum Version | Notes |
| :--- | :--- | :--- |
| **Python** | `>= 3.10` | Required by `pyproject.toml` |
| **PyTorch** | `>= 2.0` | Required for `F.scaled_dot_product_attention` and `torch.compiler` checks |
| **NumPy** | Any recent | Used for data/reproducibility utilities |
| **pytest** *(optional)* | Any recent | For running the offline CPU unit test suite |
| **tensorboard**, **torchinfo** *(optional)* | Any recent | Used in the experiment notebooks for logging and model summaries |

---

## Installation

```bash
# Editable install
pip install -e .

# With dev dependencies (pytest)
pip install -e ".[dev]"
```

---

## Quickstart

### 1. Causal Text Language Model (`GPT2`)

```python
import torch
from modlm.architectures import GPT2
from modlm.data import ByteBPE
from modlm.training import generate

corpus = "To be, or not to be, that is the question.\n" * 10
tokenizer = ByteBPE()
tokenizer.train(corpus, vocab_size=280, special_tokens=["<|endoftext|>"])

model = GPT2(
    vocab_size=tokenizer.vocab_size,
    block_size=32,
    n_layer=2,
    n_head=2,
    n_embd=32,
    dropout=0.0,
    causal=True,
    pos_emb="learned",  # or "rope"
)

ids = torch.tensor([tokenizer.encode("To be, or not to be")], dtype=torch.long)
logits, loss = model(ids[:, :-1], targets=ids[:, 1:])
print("Logits:", logits.shape, "| Loss:", round(loss.item(), 4))

print(generate(model, tokenizer, prompt="To be", max_new_tokens=8, device="cpu"))
```

### 2. Bidirectional Protein Masked Language Model

```python
import torch
from modlm.architectures import GPT2
from modlm.data import ProteinTokenizer

tokenizer = ProteinTokenizer()  # 26 IUPAC residues + 5 special tokens
model = GPT2(
    vocab_size=32,      # padded to 32 for Tensor Core alignment
    block_size=128,
    n_layer=2,
    n_head=4,
    n_embd=64,
    dropout=0.0,
    causal=False,       # bidirectional attention for MLM
    pos_emb="rope",
)

ids = torch.tensor([tokenizer.encode("MVLSPADKTN", add_bos=True, add_eos=True)])
logits, _ = model(ids)
print("Protein logits:", logits.shape)  # (1, 12, 32)
```

---

## Create Your Own Custom Block & Architecture

`modlm` is built to be extended. Here is how to add a custom MLP variant (e.g., `SwiGLU`), compose it into a custom `TransformerBlock`, and wire it into a custom architecture.

### Step 1: Add a Custom MLP Layer (`src/modlm/blocks/mlp.py`)

```python
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, n_embd, hidden_dim=None, dropout=0.1):
        super().__init__()
        hidden_dim = hidden_dim or int(8 * n_embd / 3)
        self.w_gate = nn.Linear(n_embd, hidden_dim, bias=False)
        self.w_up = nn.Linear(n_embd, hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, n_embd, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.c_proj(F.silu(self.w_gate(x)) * self.w_up(x)))
```

Export it in `src/modlm/blocks/__init__.py` by adding `SwiGLU` to `__all__`.

### Step 2: Compose a Custom Transformer Block (`src/modlm/blocks/transformer.py`)

Subclass `BaseTransformer` to combine `RMSNorm`, `MultiheadAttention`, and `SwiGLU`:

```python
from modlm.blocks.attention import MultiheadAttention
from modlm.blocks.mlp import SwiGLU
from modlm.blocks.norm import RMSNorm
from modlm.blocks.transformer import BaseTransformer


class CustomBlock(BaseTransformer):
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

### Step 3: Build Your Custom Architecture (`src/modlm/architectures/`)

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from modlm.blocks import RMSNorm, RotaryEmbedding


class CustomLM(nn.Module):
    def __init__(self, vocab_size, block_size=128, n_layer=4, n_head=4, n_embd=128, dropout=0.1):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.rope = RotaryEmbedding(n_embd // n_head, block_size)
        self.blocks = nn.ModuleList([
            CustomBlock(n_embd, n_head, block_size, dropout=dropout, causal=True)
            for _ in range(n_layer)
        ])
        self.ln_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

        # Weight tying + residual c_proj scaling
        self.wte.weight = self.lm_head.weight
        residual_std = 0.02 / math.sqrt(2 * n_layer)
        with torch.no_grad():
            for pn, p in self.named_parameters():
                if pn.endswith("c_proj.weight"):
                    p.normal_(mean=0.0, std=residual_std)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.wte(idx)
        rotary_pos_emb = self.rope(T)
        for block in self.blocks:
            x, _ = block(x, rotary_pos_emb=rotary_pos_emb)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)) if targets is not None else None
        return logits, loss
```

For full conventions (KV-cache support, `_is_compiling()` guards, custom `BaseAttention`, and unit testing), see [docs/extending.md](docs/extending.md).

---

## Notebooks

End-to-end training & evaluation walkthroughs:

- **[GPT-2 Text Causal LM](notebooks/gpt2-text.ipynb)** — ByteBPE tokenizer training, Tiny Shakespeare causal pretraining, TensorBoard logging, KV-cached streaming generation, and Bits-Per-Byte benchmarking.
- **[GPT-2 Protein MLM](notebooks/gpt2-protein.ipynb)** — UniProt Swiss-Prot homology-grouped splitting, `FastProteinMLMLoader`, mixed-precision (`bf16`/`fp16`) training with gradient accumulation, and masked residue reconstruction.

---

## Documentation

Detailed API and architecture guides live in [`docs/`](docs/README.md):

- [Blocks Reference](docs/blocks.md) — Attention, MLP, Norms, Embeddings, RoPE, TransformerBlock
- [Architectures Reference](docs/architectures.md) — `GPT2` (causal & MLM), weight tying, initialization, KV cache
- [Data & Tokenizers](docs/data.md) — `ByteBPE`, `ProteinTokenizer`, `get_batch`, `FastProteinMLMLoader`
- [Training & Evaluation](docs/training.md) — `RawAdamW`, `get_lr`, `generate`, `stream_generate`, `compute_bpb`, `benchmark_run`
- [Extending `modlm`](docs/extending.md) — Adding custom layers, blocks, architectures, and tests

---

## Repository Structure

```text
.
├── docs/                 # Detailed module and extension documentation
├── LICENSE               # MIT License
├── notebooks/            # End-to-end text & protein experiment notebooks
├── pyproject.toml        # Package metadata & dependencies
├── README.md
├── src/modlm/
│   ├── architectures/    # Model classes (gpt2.py)
│   ├── blocks/           # Reusable layers (attention, embedding, mlp, norm, transformer)
│   ├── data/             # Tokenizers & loaders (text, protein)
│   └── training/         # Optimizers, schedulers, eval, generation, utils
└── tests/                # Fast offline CPU unit tests mirroring src/modlm/
```

---

## Running Tests

All unit tests run offline on CPU:

```bash
PYTHONPATH=src pytest -v
```

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for setup, test commands, and code conventions. Bug reports and feature requests go through the [issue templates](.github/ISSUE_TEMPLATE).

---

## License

Released under the [MIT License](LICENSE).
