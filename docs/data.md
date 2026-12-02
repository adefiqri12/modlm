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

