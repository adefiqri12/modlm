# `modlm`

**A clean, modular, from-scratch PyTorch framework for building Language Models (LLMs) and Protein Language Models (pLMs).**

`modlm` stands for modular language models — built from small, reusable pieces you can combine into the model you need.

The framework keeps model components, complete architectures, data tools, and training utilities separate. Each part is easy to read, change, and replace — whether you are training on text, working with protein sequences, or experimenting with a new Transformer design.

---

## Features

- **Composable building blocks.** Attention, normalization, embeddings, feed-forward layers, and Transformer blocks are implemented as standalone pieces you can reuse or swap out.
- **Flexible GPT-2 architecture.** One model supports both causal language modeling for text generation and bidirectional masked language modeling for protein sequences, with configurable positional encoding and weight tying.
- **Ready-to-use data tools.** Includes tokenizers and loaders for text, chat SFT, and protein workflows, covering byte-level BPE, Gemma-4 style chat turn formatting, protein sequence tokenization, batching, and masked-language-model data preparation.
- **Minimal training utilities.** Comes with a lightweight training stack for optimization, learning-rate scheduling, generation, evaluation, and reproducible experiments.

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

The example below walks through a complete text-model loop in a few lines: train a small byte-level tokenizer on a sample corpus, build a compact causal model, run one forward pass to check the loss, then generate a short continuation from a prompt. Everything runs on CPU in seconds, so you can confirm the setup works before scaling up to real data.

```python
import torch
from modlm.architectures import GPT2
from modlm.data import BPETokenizer
from modlm.training import generate

# Train a small text tokenizer and build a causal model
tokenizer = BPETokenizer()
tokenizer.train("To be, or not to be, that is the question.\n" * 10, vocab_size=280)
model = GPT2(vocab_size=tokenizer.vocab_size, block_size=32, n_layer=2, n_head=2, n_embd=32)

# Train on a tiny example
ids = torch.tensor([tokenizer.encode("To be, or not to be")])
logits, loss = model(ids[:, :-1], targets=ids[:, 1:])

# Generate text
print(generate(model, tokenizer, prompt="To be", max_new_tokens=8, device="cpu"))
```

For a protein masked language model example and full training workflows, see the [notebooks](notebooks/) and [docs](docs/README.md).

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

- **[GPT-2 Text Causal LM](notebooks/gpt2-text.ipynb)** — BPETokenizer training, Tiny Shakespeare causal pretraining, TensorBoard logging, KV-cached streaming generation, and Bits-Per-Byte benchmarking.
- **[GPT-2 Chat Assistant](notebooks/gpt2-chat.ipynb)** — Single-phase SFT on `databricks-dolly-15k` with ChatML `<|im_start|>` / `<|im_end|>` chat tokens, `ChatSFTLoader` loss masking, KV-cached `generate_chat_reply`, and chat response evaluation.
- **[GPT-2 Protein MLM](notebooks/gpt2-protein.ipynb)** — UniProt Swiss-Prot homology-grouped splitting, `FastProteinMLMLoader`, mixed-precision (`bf16`/`fp16`) training with gradient accumulation, and masked residue reconstruction.

---

## Documentation

Detailed API and architecture guides live in [`docs/`](docs/README.md):

- [Blocks Reference](docs/blocks.md) — Attention, MLP, Norms, Embeddings, RoPE, TransformerBlock
- [Architectures Reference](docs/architectures.md) — `GPT2` (causal & MLM), weight tying, initialization, KV cache
- [Data & Tokenizers](docs/data.md) — `BPETokenizer`, `ProteinTokenizer`, `get_batch`, `FastProteinMLMLoader`, `ChatSFTLoader`, chat formatting
- [Training & Evaluation](docs/training.md) — `RawAdamW`, `get_lr`, `generate`, `stream_generate`, `generate_chat_reply`, `compute_bpb`, `benchmark_run`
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
│   ├── data/             # Tokenizers & loaders (text, protein, chat)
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
