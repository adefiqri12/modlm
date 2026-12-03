# Data & Tokenizers Reference (`modlm.data`)

Tokenizers and dataset loaders for both natural language and protein sequences live in `src/modlm/data/`.

```python
from modlm.data import (
    GPT2_SPLIT_PATTERN,
    GPT4_SPLIT_PATTERN,
    ByteBPE,
    ProteinTokenizer,
    get_batch,
    read_fasta,
    read_fasta_grouped,
    FastProteinMLMLoader,
    PAD_TOKEN,
    START_OF_TURN_TOKEN,
    END_OF_TURN_TOKEN,
    EOS_TOKEN,
    CHAT_SPECIAL_TOKENS,
    format_dolly_messages,
    format_chat_prompt,
    encode_chat_example,
    ChatSFTLoader,
    load_dolly_15k,
)
```

---

## Tokenizers (`modlm.data.tokenizers`)

### `ByteBPE(pattern=GPT4_SPLIT_PATTERN)`

Pure-Python byte-level Byte Pair Encoding tokenizer with regex pre-tokenization and special-token protection.

- **Base vocabulary:** 256 raw byte tokens (`0..255`).
- **Pre-tokenization patterns:**
  - `GPT2_SPLIT_PATTERN`: Standard GPT-2 regex split pattern.
  - `GPT4_SPLIT_PATTERN` *(default)*: GPT-2 pattern with case-insensitive contraction matching.
- **Key Methods:**
  - `train(text, vocab_size=512, special_tokens=None)` — Learns `vocab_size - 256 - len(special_tokens)` BPE merges using `Counter`-weighted unique chunks, then assigns contiguous IDs to `special_tokens`.
  - `register_special_tokens(special_tokens)` — Registers a `{token_str: token_id}` mapping.
  - `encode(text, allowed_special="all")` — Encodes text into token IDs (`allowed_special` supports `"all"`, `"none"`, or a `set` of allowed token strings).
  - `decode(ids)` — Decodes token IDs back to UTF-8 strings (`errors="replace"`).
  - `save(path)` / `ByteBPE.load(path)` — JSON serialization of pattern, merges, and special tokens.
- **Property:** `vocab_size` returns `len(self.vocab) + len(self.special_tokens)`.

### `ProteinTokenizer(special_tokens=None)`

Fixed-alphabet tokenizer for amino acid sequences—no `.train()` step required.

- **Default Special Tokens (`0..4`):** `("<bos>", "<pad>", "<eos>", "<unk>", "<mask>")`
- **Residues (`26` total):**
  - 20 canonical amino acids: `A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y`
  - 6 ambiguous / rare IUPAC residues: `X` (unknown), `B` (D/N), `Z` (E/Q), `U` (Selenocysteine), `O` (Pyrrolysine), `J` (L/I)
- **Total default `vocab_size`:** `31` (5 special tokens + 26 residues).
- **Convenience attributes:** `bos_token_id`, `pad_token_id`, `eos_token_id`, `unk_token_id`, `mask_token_id`.
- **Key Methods:**
  - `encode(text, allowed_special="all", add_bos=False, add_eos=False)` — Ignores whitespace, uppercases residues, and maps unknown characters to `<unk>`.
  - `decode(ids, skip_special_tokens=False)` — Decodes IDs back to sequence string.
  - `save(path)` / `ProteinTokenizer.load(path)` — JSON serialization.

---

## Text Data Loader (`modlm.data.text`)

### `get_batch(split, train_data, val_data, device, batch_size=32, block_size=128)`

Samples random contiguous chunks of length `block_size` from a 1D token tensor (`train_data` or `val_data`), returning `(x, y)` on `device` where `y` is `x` shifted right by 1 token.

---

## Protein Data Loaders (`modlm.data.protein`)

### `read_fasta(path)`

Generator yielding concatenated uppercase/raw sequence strings from a `.fasta.gz` file.

### `read_fasta_grouped(path)`

Parses a gzipped UniProt/Swiss-Prot FASTA file and groups sequences by gene/family prefix (e.g. `>sp|P69905|HBA_HUMAN` → key `"HBA"`). Splitting by group keys prevents homology leakage between train and validation sets.

### `FastProteinMLMLoader`

High-throughput, memory-efficient Masked Language Modeling batch loader:

```python
loader = FastProteinMLMLoader(
    sequences,
    tokenizer,
    batch_size=32,
    block_size=512,
    mask_prob=0.15,
    pool_batches=16,
    bucket_multiple=64,
    device="cuda",
)
x, y, attention_mask = loader.get_batch()
```

**How it works:**
1. **CSR `uint8` Packing:** Encodes all sequences (with `<bos>` and `<eos>`) into a single flat `torch.uint8` tensor plus CSR `offsets`, cutting RAM usage dramatically compared to Python lists.
2. **Pool-and-Bucket Batching:** Samples `batch_size * pool_batches` sequences, random-crops any sequence longer than `block_size`, sorts by length to minimize padding waste, groups into batches, and shuffles batch order so training does not see curriculum length spikes.
3. **Compile-Friendly Padding:** Rounds batch `seq_len` up to the nearest multiple of `bucket_multiple` (default `64`) to avoid `torch.compile` recompilation thrashing.
4. **BERT/ESM 80/10/10 Masking:** Selects `mask_prob` of non-special residue tokens: 80% replaced with `<mask>`, 10% replaced with a random residue ID, 10% left unchanged. Unmasked and pad positions get target `-100` (`ignore_index`).
5. **Async CUDA Transfer:** Uses `pin_memory().to(device, non_blocking=True)` when `device` is CUDA.

---

## Chat SFT Data & Formatting (`modlm.data.chat`)

Utilities for Gemma-4 style multi-turn chat formatting, assistant-only loss masking, and `databricks-dolly-15k` supervised fine-tuning.

### Special Tokens & Role Normalization

- **`CHAT_SPECIAL_TOKENS`:** `(PAD_TOKEN, START_OF_TURN_TOKEN, END_OF_TURN_TOKEN, EOS_TOKEN)`
  - `PAD_TOKEN = "<|pad|>"`
  - `START_OF_TURN_TOKEN = "<|turn>"`
  - `END_OF_TURN_TOKEN = "<turn|>"`
  - `EOS_TOKEN = "<|eos|>"`
- **Role normalization:** `"system"` → `"system"`, `"user"` → `"user"`, `"assistant"` / `"model"` → `"model"`. Any other role raises `ValueError`.

### `format_chat_prompt(messages, add_generation_prompt=True)`

Formats a list of `{"role": ..., "content": ...}` dicts (or a single string, treated as a `"user"` message) into turn-delimited text:

```text
<|turn>user
Hello!<turn|>
<|turn>model
```

When `add_generation_prompt=True`, appends `<|turn>model\n` so the model immediately generates the assistant's reply.

### `encode_chat_example(messages, tokenizer, block_size=256)`

Encodes a conversation into `(x, y)` token tensors of length `<= block_size` for next-token SFT:

- Requires `START_OF_TURN_TOKEN` and `END_OF_TURN_TOKEN` in `tokenizer.special_tokens`.
- Masks `"system"`, `"user"`, and `<|turn>model\n` header tokens with `-100` so cross-entropy loss is computed only on model reply tokens and the trailing `<turn|>` token.
- When a conversation exceeds `block_size + 1` tokens, truncates while preserving at least `min(16, (block_size + 1) // 2)` reply tokens and ending on `<turn|>`.

### `format_dolly_messages(row)` & `load_dolly_15k(data_dir="datasets", val_ratio=0.05, seed=42)`

- `format_dolly_messages(row)` converts a `databricks-dolly-15k` JSON row (`instruction`, optional `context`, `response`) into a two-turn `user` / `assistant` message list.
- `load_dolly_15k(...)` downloads `databricks-dolly-15k.jsonl` into `data_dir` if not already present, filters valid rows, shuffles deterministically with `seed`, and returns `(train_examples, val_examples)`.

### `ChatSFTLoader(examples, tokenizer, block_size=256, batch_size=32, device="cpu")`

Pre-encodes conversations via `encode_chat_example` (requires `PAD_TOKEN` in `tokenizer.special_tokens`) and yields dynamically padded `(xb, yb)` batches on `device` (padding inputs with `<|pad|>` and targets with `-100` up to `min(max_len, block_size)`):

- `get_batch()` — Samples a random batch of size `batch_size` for training.
- `iter_batches(max_batches=None)` — Iterates sequentially over `samples` for deterministic validation evaluation.

