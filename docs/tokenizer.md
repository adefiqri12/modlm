# Tokenizers Reference (`modlm.data.tokenizers`)

`modlm` provides three domain-specific tokenizers in `src/modlm/data/tokenizers.py` (re-exported from `modlm.data`), covering subword text modeling, raw byte modeling, and protein sequence modeling.

```python
from modlm.data import (
    GPT2_SPLIT_PATTERN,
    GPT4_SPLIT_PATTERN,
    BPETokenizer,
    ByteTokenizer,
    ProteinTokenizer,
)
```

![modlm tokenizers architecture](images/tokenizers-architecture.png)

---

## Choosing a Tokenizer

| Tokenizer | Domain | Training Required? | Vocabulary Size | Output of `encode()` |
| :--- | :--- | :--- | :--- | :--- |
| [`BPETokenizer`](#bpetokenizer) | Natural language & chat SFT | Yes (`.train()`) | `256 + len(merges) + len(special_tokens)` | `list[int]` |
| [`ByteTokenizer`](#bytetokenizer) | Raw UTF-8 byte streams | No (fixed) | `256` | `list[{"input_ids": np.ndarray}]` (`uint8`) |
| [`ProteinTokenizer`](#proteintokenizer) | Amino acid sequences (MLM) | No (fixed) | `31` (default: 5 special + 26 residues) | `list[int]` |

---

## `BPETokenizer`

`BPETokenizer` is a pure-Python **byte-level Byte Pair Encoding** tokenizer with regex pre-tokenization and special-token protection. Because its base vocabulary covers all 256 raw byte values (`0..255`), it can encode any valid UTF-8 text—including punctuation, emojis, and code—without ever producing `<unk>` tokens.

### How It Works

1. **Special-token protection:** Before pre-tokenization or training, `BPETokenizer` splits input text on registered special tokens (matched longest-first to avoid prefix collisions). Special tokens are never split into bytes or merged with neighboring text.
2. **Regex pre-tokenization:** Ordinary text segments are split into chunks using a compiled regex pattern so merges do not cross word/punctuation/number boundaries.
3. **Byte conversion:** Each chunk is encoded as UTF-8 bytes (`0..255`).
4. **Iterative BPE merges:**
   - During **training**, `BPETokenizer` counts unique regex chunks once with `collections.Counter` and repeatedly merges the highest-frequency adjacent pair `(p0, p1)` into a new token ID (`256, 257, ...`).
   - During **encoding**, `_encode_chunk` repeatedly merges the lowest-rank (earliest-learned) pair present in `self.merges` until no mergeable pairs remain.

### Pre-Tokenization Patterns

| Constant | Behavior |
| :--- | :--- |
| `GPT4_SPLIT_PATTERN` *(default)* | GPT-2 regex pattern with case-insensitive English contraction matching (`(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)`), letters, numbers, punctuation, and whitespace rules. |
| `GPT2_SPLIT_PATTERN` | Standard GPT-2 regex split pattern (lowercase contractions only). |

### Constructor & Properties

```python
tokenizer = BPETokenizer(pattern=GPT4_SPLIT_PATTERN)
```

- `pattern`: A compiled `re.Pattern` or regex `str` (compiled on initialization).
- `tokenizer.vocab_size`: Property returning `len(self.vocab) + len(self.special_tokens)`.
- `tokenizer.vocab`: `{int: bytes}` mapping for byte and merged tokens.
- `tokenizer.merges`: `{(int, int): int}` mapping of learned merge pairs to new token IDs.
- `tokenizer.special_tokens` / `tokenizer.inverse_special_tokens`: `{str: int}` and `{int: str}` mappings.

### Methods

- **`train(text, vocab_size=512, special_tokens=None)`**
  - Resets `merges`, `vocab`, `special_tokens`, and `inverse_special_tokens`.
  - Requires `vocab_size >= 256 + len(special_tokens)` (raises `AssertionError` otherwise).
  - Learns up to `vocab_size - 256 - len(special_tokens)` merges (stopping early if no pairs remain), then assigns contiguous IDs starting at `256 + len(self.merges)` to `special_tokens`.
- **`register_special_tokens(special_tokens)`**
  - Registers a `{token_str: token_id}` dict and updates `inverse_special_tokens`. Useful when adding special tokens after loading or training.
- **`encode(text, allowed_special="all")`**
  - Encodes `text` into `list[int]`.
  - `allowed_special` controls special-token handling:
    - `"all"` *(default)*: recognizes all registered `self.special_tokens`.
    - `"none"`: treats special-token strings as ordinary text.
    - `set[str]`: recognizes only the specified subset of `self.special_tokens`.
    - Any other value raises `ValueError`.
- **`decode(ids)`**
  - Converts `ids` back to a UTF-8 `str` using `errors="replace"` (safe against partial multi-byte sequences). Raises `ValueError` if an ID is in neither `vocab` nor `inverse_special_tokens`.
- **`save(path)` / `BPETokenizer.load(path)`**
  - Serializes `pattern`, `merges`, and `special_tokens` to/from JSON (`UTF-8`).

### Example

```python
from modlm.data import BPETokenizer

tok = BPETokenizer()
tok.train("hello world! hello modlm!", vocab_size=270, special_tokens=["<|endoftext|>"])

ids = tok.encode("hello modlm!<|endoftext|>")
text = tok.decode(ids)
assert text == "hello modlm!<|endoftext|>"

tok.save("bpe.json")
tok2 = BPETokenizer.load("bpe.json")
```

---

## `ByteTokenizer`

`ByteTokenizer` is a zero-training, byte-level tokenizer that maps UTF-8 bytes directly to `np.uint8` token IDs (`0..255`). Unlike `BPETokenizer` and `ProteinTokenizer`, its `encode()` method operates on **batches of strings** and returns NumPy arrays.

### Attributes

| Attribute | Value | Description |
| :--- | :--- | :--- |
| `vocab_size` | `256` | Fixed byte vocabulary (`0..255`). |
| `bos_idx` | `254` | Byte value inserted when `add_bos=True`. |
| `eos_idx` | `255` | Byte value appended when `add_eos=True`. |
| `dtype` | `np.uint8` | Output NumPy array dtype. |

> [!NOTE]
> `bos_idx` (`254`) and `eos_idx` (`255`) reuse the top two byte values of the `0..255` range (which never appear in valid UTF-8 text, since `0xFE` and `0xFF` are invalid UTF-8 lead bytes).

### Methods

- **`encode(seqs, add_bos=False, add_eos=False, **kwargs)`**
  - Takes `seqs: list[str]` and returns `list[dict]`, where each element is `{"input_ids": np.ndarray}` of shape `(T,)` and dtype `np.uint8`.
- **`decode(tokens, **kwargs)`**
  - Takes a 1D `np.ndarray` or `list[int]`, converts it via `bytearray(tokens)`, and decodes as UTF-8 (`**kwargs` are forwarded to `bytes.decode`, e.g. `errors="replace"`).

### Example

```python
from modlm.data import ByteTokenizer

tok = ByteTokenizer()
batch = tok.encode(["hello", "world"], add_bos=True, add_eos=True)
# batch[0]["input_ids"] -> array([254, 104, 101, 108, 108, 111, 255], dtype=uint8)

text = tok.decode(batch[0]["input_ids"][1:-1])  # "hello"
```

---

## `ProteinTokenizer`

`ProteinTokenizer` is a fixed-alphabet character-level tokenizer for amino acid sequences—no `.train()` step is required. It is designed for Masked Language Modeling (MLM) pipelines such as `FastProteinMLMLoader`.

### Vocabulary Layout (Default `vocab_size = 31`)

Special tokens are registered first (`0..N-1`), followed immediately by the 26 IUPAC amino acid residues (`N..N+25`):

| IDs | Category | Tokens |
| :--- | :--- | :--- |
| `0..4` | `DEFAULT_SPECIAL_TOKENS` | `<bos>` (`0`), `<pad>` (`1`), `<eos>` (`2`), `<unk>` (`3`), `<mask>` (`4`) |
| `5..24` | 20 canonical amino acids | `A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y` |
| `25..30` | 6 ambiguous / rare IUPAC residues | `X` (unknown), `B` (D/N), `Z` (E/Q), `U` (Selenocysteine), `O` (Pyrrolysine), `J` (L/I) |

### Constructor & Convenience Attributes

```python
tokenizer = ProteinTokenizer(special_tokens=None)
```

- `special_tokens`: Optional sequence of special token strings. Defaults to `("<bos>", "<pad>", "<eos>", "<unk>", "<mask>")`.
- `vocab_size`: Property returning `len(self.vocab)`.
- Convenience ID accessors (set to `None` if omitted from custom `special_tokens`):
  - `bos_token_id`
  - `pad_token_id`
  - `eos_token_id`
  - `unk_token_id`
  - `mask_token_id`

### Methods

- **`encode(text, allowed_special="all", add_bos=False, add_eos=False)`**
  - Optionally prepends `bos_token_id` (`add_bos=True`) and appends `eos_token_id` (`add_eos=True`); raises `ValueError` if the corresponding token is not registered.
  - Respects `allowed_special` (`"all"`, `"none"`, or a `set[str]`), matching special tokens longest-first.
  - For ordinary characters: skips whitespace (`ch.isspace()`), uppercases each character (`ch.upper()`), and maps unknown characters to `unk_token_id` (or raises `ValueError` if `<unk>` is not in `special_tokens`).
- **`decode(ids, skip_special_tokens=False)`**
  - Concatenates residue and special-token strings back into a `str`. Set `skip_special_tokens=True` to omit special tokens. Raises `ValueError` on unknown IDs.
- **`save(path)` / `ProteinTokenizer.load(path)`**
  - Serializes `special_tokens` and `residues` to/from JSON (`indent=2`).

### Example

```python
from modlm.data import ProteinTokenizer

tok = ProteinTokenizer()
ids = tok.encode("m k t <mask> a", add_bos=True, add_eos=True)
# [0, 15, 13, 21, 4, 5, 2]

seq = tok.decode(ids, skip_special_tokens=True)  # "MKTA"
```

