# `modlm` Documentation

`modlm` is a modular, from-scratch PyTorch framework for building, training, and experimenting with **Causal Language Models** (text) and **Masked Language Models** (proteins).

Every component is written to be readable, hackable, and composable—shared Transformer blocks feed multiple architectures, tokenizers, data loaders, and training utilities.

---

## Documentation Map

| Guide | What It Covers |
| :--- | :--- |
| [Blocks Reference](blocks.md) | `MultiheadAttention`, `LlamaGQAttention`, `BaseAttention`, `MLP`, `BaseMLP`, `SwiGLUMLP`, `RMSNorm`, `RawLayerNorm`, `RotaryEmbedding`, `LearnedPositionalEmbedding`, `TransformerBlock`, `LlamaBlock`, `BaseTransformer` |
| [Architectures Reference](architectures.md) | `GPT2` (causal & bidirectional MLM) and `Llama3` (causal, GQA + SwiGLU), weight initialization, weight tying, KV caching, and `forward()` options |
| [Tokenizers Reference](tokenizer.md) | `BPETokenizer`, `ByteTokenizer`, `ProteinTokenizer`, `GPT2_SPLIT_PATTERN`, `GPT4_SPLIT_PATTERN` |
| [Data Loaders](data.md) | `get_batch`, `read_fasta`, `read_fasta_grouped`, `FastProteinMLMLoader`, `ChatSFTLoader`, `format_chat_prompt`, `encode_chat_example`, `load_dolly_15k` |
| [Training & Evaluation](training.md) | `RawAdamW`, `get_lr`, `generate`, `stream_generate`, `generate_chat_reply`, `estimate_loss_causal`, `estimate_loss_chat`, `estimate_loss_mlm`, `score_chat_responses`, `compute_bpb`, `benchmark_run`, `set_seed_strict` |
| [Extending `modlm`](extending.md) | Step-by-step recipes for adding custom MLP variants, attention/norm layers, custom architectures, and unit tests |

---

## High-Level Architecture

![GPT-2 model: tokenized text, token embedding, positional embedding, N repeated transformer blocks of attention, layer normalization and feed forward, then output layer](images/gpt2-architecture.png)

Data flows bottom to top: `Tokenized Text (B, T)` → embeddings → `n_layer` Transformer blocks → `ln_f` → `lm_head` → logits `(B, T, V)`.

```text
  Tokens (B, T)
       │
       ▼
  wte (Embedding) ──(+ wpe if pos_emb="learned")──▶ Dropout
       │
       ▼
  ┌─────────────────────────────────────────────────────────┐
  │  TransformerBlock  (× n_layer)                          │
  │   ├─ x = x + MultiheadAttention(ln_1(x), rope/mask/kv)  │
  │   └─ x = x + MLP(ln_2(x))                               │
  └─────────────────────────────────────────────────────────┘
       │
       ▼
  ln_f (LayerNorm) ──▶ lm_head (weight-tied to wte) ──▶ Logits (B, T, V)
```

---

## Notebooks

- [GPT-2 Causal Text LM (`notebooks/gpt2-text.ipynb`)](../notebooks/gpt2-text.ipynb) — End-to-end BPETokenizer + causal GPT-2 training on Tiny Shakespeare with streaming KV-cache generation and BPB benchmarking.
- [GPT-2 Chat Assistant (`notebooks/gpt2-chat.ipynb`)](../notebooks/gpt2-chat.ipynb) — Single-phase chat SFT on `databricks-dolly-15k` using ChatML `<|im_start|>` / `<|im_end|>` tokens, `ChatSFTLoader`, KV-cached `generate_chat_reply`, and chat evaluation metrics.
- [GPT-2 Protein MLM (`notebooks/gpt2-protein.ipynb`)](../notebooks/gpt2-protein.ipynb) — End-to-end bidirectional MLM pretraining on UniProt Swiss-Prot with homology-grouped splits, length-bucketed loading, AMP (`bf16`/`fp16`), and masked residue reconstruction.

