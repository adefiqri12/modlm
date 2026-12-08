# Tokenizers Reference (modlm.data.tokenizers)

A model never reads the characters you typed. It reads numbers. A tokenizer is the layer that turns text into those numbers and then turns them back into text. The numbers are only IDs; the model learns what each ID means from the data it trains on. If two different strings produce the same ID, the model cannot tell them apart. If a string is split one way during training and another way at inference, the model sees a different input from the one it learned from.

That makes the tokenizer a design decision. It shapes every sequence before the model sees it. The unit it chooses decides how long every sequence is and how big the vocabulary has to be. A vocabulary of whole words handles English well but becomes enormous when text has typos, names, or code. A vocabulary of single bytes is tiny and can represent anything, but it makes even a short sentence long. Byte pair encoding sits between those choices by learning which pieces of text actually repeat, then spending vocabulary slots on those pieces.

For protein sequences the unit is already given by biology. An amino acid is a letter in a small alphabet, so there is nothing to discover. The tokenizer only has to map each residue to a stable ID and decide what to do with gaps, masks, and unusual residues.

modlm has three tokenizers in src/modlm/data/tokenizers.py, re-exported from modlm.data. They cover subword text, raw bytes, and amino acid sequences. All three follow the same idea: encode turns strings into IDs, and decode turns IDs back into strings. What changes is how the vocabulary is built, whether training is needed, and what the encode call returns.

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

## Choosing a tokenizer

| Tokenizer | Domain | Training Required? | Vocabulary Size | Output of `encode()` |
| :--- | :--- | :--- | :--- | :--- |
| [`BPETokenizer`](#bpetokenizer) | Natural language & chat SFT | Yes (`.train()`) | `256 + len(merges) + len(special_tokens)` | `list[int]` |
| [`ByteTokenizer`](#bytetokenizer) | Raw UTF-8 byte streams | No (fixed) | `256` | `list[{"input_ids": np.ndarray}]` (`uint8`) |
| [`ProteinTokenizer`](#proteintokenizer) | Amino acid sequences (MLM) | No (fixed) | `31` (default: 5 special + 26 residues) | `list[int]` |

Two of the three have fixed vocabularies. Give the byte tokenizer or the protein tokenizer the same input twice and you get the same IDs both times, even across processes. That makes them easy to use in a data pipeline: there is no learned file to keep beside the model checkpoint. They need no fitting step because their alphabets are already fixed.

The BPE tokenizer learns its merge table from a corpus. A corpus is where the tokenizer sees which sequences of characters keep coming back. Common fragments earn a place in the vocabulary, so a model can read a frequent word as one ID instead of ten. That pays off in sequence length, which matters because attention work grows quickly with longer inputs. The cost is an extra step before training and a merge table that has to be saved and loaded with the model.

Vocabulary size pulls in the other direction. Every ID needs its own row in the embedding matrix, so a larger vocabulary uses more memory even when many of those IDs are rare. A byte vocabulary is the smallest possible choice for UTF-8 text, but it gives a long sequence because a single character can take several bytes. BPE is a way to buy shorter sequences with a modest vocabulary.

Use the BPE tokenizer for natural language and chat data, where common words and fragments repeat. Use the byte tokenizer when the input may contain anything and you want no vocabulary assumptions. Use the protein tokenizer when the input is amino acid sequences, especially for masked language modeling.

One practical difference is worth knowing before you write a training loop. The BPE and protein tokenizers take one string and return a list of IDs. The byte tokenizer takes a list of strings and returns a list of dictionaries, each holding one array of IDs. That shape fits dataset loaders, so passing a single string to the byte tokenizer will not work. Wrap it in a list.

---

## BPETokenizer

Byte pair encoding starts from bytes and repeatedly glues together the pairs it sees most often. A word that appears throughout a corpus can become one token. A rare word stays broken into smaller pieces, and the model can still represent it because every byte has a token of its own. This is why the tokenizer never needs an unknown token for UTF-8 text: any valid text can be written as bytes.

### How it works

Special strings are handled first. If your data contains tokens such as an end-of-text marker, those strings must survive intact. The tokenizer splits input on every registered special string and matches the longest one first, so a short marker cannot cut into a longer one that starts with the same characters. Special strings are never turned into bytes and never merged with the text around them.

The remaining text is split into chunks with a regular expression. This step is called pre-tokenization. Its job is to keep merges inside sensible boundaries, so a merge never joins the end of one word to the start of the next. Punctuation and numbers are separated for the same reason.

Each chunk is then written as UTF-8 bytes. Since the base alphabet covers all 256 byte values, no character can fall outside it. Emoji, punctuation, source code, and mixed scripts all become sequences of bytes.

The final step applies merges. During training, the tokenizer counts each unique chunk once, then looks at every adjacent pair of bytes or tokens and merges the most frequent pair. It adds the new token to the vocabulary and repeats until it has reached the requested size or no pair remains worth merging. During encoding, no counting happens. The tokenizer walks the learned merges in the order they were added and merges any pair it finds, stopping when nothing else matches. The order matters because a merge learned earlier has priority over one learned later.

### Pre-tokenization patterns

| Constant | Behavior |
| :--- | :--- |
| `GPT4_SPLIT_PATTERN` *(default)* | GPT-2 regex pattern with case-insensitive English contraction matching (`(?i:'s\|'t\|'re\|'ve\|'m\|'ll\|'d)`), letters, numbers, punctuation, and whitespace rules. |
| `GPT2_SPLIT_PATTERN` | Standard GPT-2 regex split pattern (lowercase contractions only). |

The pattern decides where a word may be cut. A split inside a word forces the model to rebuild that word from pieces. A split that leaves punctuation attached to a word can hide the boundary between a word and a sentence mark. The default pattern also matches contractions written with mixed case, so a string such as "DON'T" is treated the same way as "don't". The older pattern only matches lowercase contractions.

### Constructor and properties

```python
tokenizer = BPETokenizer(pattern=GPT4_SPLIT_PATTERN)
```

You can pass a compiled regular expression or a plain string, and the tokenizer compiles it when it is created. The vocabulary maps each token ID to the byte string it stands for. The merge table records which pairs were joined and in what order. The special token maps go in both directions, from string to ID and from ID back to string. The reported vocabulary size counts byte tokens, learned tokens, and special tokens together.

### Methods

Training learns the merge table from a text corpus. It clears any earlier merges and special tokens first, so each run starts from a clean state. The requested vocabulary size has to leave space for the 256 byte values and for every special token; a size that is too small triggers an assertion. The tokenizer learns as many merges as the remaining space allows and stops early if the corpus has no more pairs to join. The last IDs go to the special tokens.

Special tokens can also be registered after training or after loading a saved tokenizer. That is useful when a downstream task adds a marker that was not known during training.

Encoding takes one string and returns a list of integer IDs. The allowed-special argument controls how registered markers are treated. The default recognizes all of them, the "none" setting treats them as ordinary text, and a set of strings names only the ones to recognize. Any other value raises an error. If no special tokens apply, the call falls back to the regex split and the learned merges.

Decoding joins the byte pieces into a UTF-8 string. A partial multi-byte sequence is replaced instead of raising, which keeps a broken slice from failing the whole call. An ID that appears in neither the vocabulary nor the special token map raises an error.

Saving writes the pattern, merges, and special tokens to a JSON file. Loading reads that file and rebuilds the tokenizer so the same text gets the same IDs after a restart.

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

## ByteTokenizer

The byte tokenizer has no vocabulary to learn. Every UTF-8 byte is its own ID, so the vocabulary is fixed at the values from zero to 255. It can encode any file, language, or emoji without a lookup table, and there is no training step to run. The trade is sequence length: a character written in a non-Latin script may take several bytes, and each of those bytes becomes a token.

### Attributes

| Attribute | Value | Description |
| :--- | :--- | :--- |
| `vocab_size` | `256` | Fixed byte vocabulary (`0..255`). |
| `dtype` | `np.uint8` | Output NumPy array dtype. |
| `bos_idx` / `bos_token_id` | `254` | Byte value inserted when `add_bos=True`. |
| `eos_idx` / `eos_token_id` | `255` | Byte value appended when `add_eos=True`. |

Encode takes a batch of strings and returns one dictionary per string. The other two tokenizers take a single string and return a plain list of IDs, so this difference is easy to miss when switching between them. The batch shape exists because the byte tokenizer feeds dataset loaders, which expect a dictionary with an input-id array.

The array type is eight-bit unsigned integer. That matches the vocabulary exactly: every valid byte ID fits, and an out-of-range value cannot be represented. It also uses half the memory of a 64-bit integer. The two highest byte values are reserved for beginning and end markers. Those values are invalid as the first byte of UTF-8 text, so they cannot collide with a real character. The shorter names and the longer names for those IDs are aliases, which keeps this tokenizer consistent with the others.

### Methods

Encoding takes a list of strings and returns one dictionary for each. The dictionary holds an array of byte IDs with dtype uint8. The beginning and end options put the reserved values at the two ends of each array, which lets a model see where a sequence starts and stops.

Decoding takes a one-dimensional array or a list of IDs, turns them into bytes, and decodes them as UTF-8. Extra keyword arguments are passed through to the standard byte decode call, so a replace strategy for broken sequences works here as well.

### Example

```python
from modlm.data import ByteTokenizer

tok = ByteTokenizer()
batch = tok.encode(["hello", "world"], add_bos=True, add_eos=True)
# batch[0]["input_ids"] -> array([254, 104, 101, 108, 108, 111, 255], dtype=uint8)

text = tok.decode(batch[0]["input_ids"][1:-1])  # "hello"
```

---

## ProteinTokenizer

The protein tokenizer treats each amino acid as one token. The alphabet is fixed by the IUPAC codes, so there is nothing to learn and a residue always receives the same ID. That matters for masked language modeling: a mask marker has to land on a known position so the model can predict the residue that belongs there. The protein loader in this project uses this tokenizer.

### Vocabulary layout (default size 31)

Special tokens come first, followed by the amino acid residues:

| IDs | Category | Tokens |
| :--- | :--- | :--- |
| `0..4` | `DEFAULT_SPECIAL_TOKENS` | `<bos>` (`0`), `<pad>` (`1`), `<eos>` (`2`), `<unk>` (`3`), `<mask>` (`4`) |
| `5..24` | 20 canonical amino acids | `A, C, D, E, F, G, H, I, K, L, M, N, P, Q, R, S, T, V, W, Y` |
| `25..30` | 6 ambiguous / rare IUPAC residues | `X` (unknown), `B` (D/N), `Z` (E/Q), `U` (Selenocysteine), `O` (Pyrrolysine), `J` (L/I) |

The layout groups tokens by role. Residues that appear often in sequences sit together at the low end of the residue range. The ambiguous codes come after them. The unknown code catches letters that are not in the alphabet, and the two ambiguity codes stand for pairs that a measurement cannot separate. The last three codes cover residues that are legal but rare.

### Constructor and convenience attributes

```python
tokenizer = ProteinTokenizer(special_tokens=None)
```

You can supply your own special strings. The default set has markers for the start of a sequence, padding, the end of a sequence, unknown residues, and masking. The reported vocabulary size is the number of entries in the mapping. Direct accessors return the ID for each common marker, and an accessor is empty when you leave that marker out of a custom set.

### Methods

Encoding takes one string and returns a list of integer IDs. The beginning and end options add the matching markers, and each raises an error if that marker was not registered. The allowed-special argument works the same way as it does in the BPE tokenizer: recognize all markers, recognize none of them, or name a set of strings. Longest strings are matched first for the same reason.

Ordinary characters are uppercased, so lowercase input and uppercase input produce the same IDs. Whitespace is skipped, which means spaces and newlines in a FASTA-style sequence do not become tokens. A character outside the alphabet becomes the unknown residue. If your custom special set has no unknown marker, the call raises an error instead of making up an ID.

Decoding joins residue and special strings into one string. You can leave the special strings out when you only want the sequence. An ID that is not in the vocabulary raises an error.

Saving and loading write the special tokens and residue list to JSON. The residue alphabet is fixed, but keeping it in the file makes the saved tokenizer readable on its own.

### Example

```python
from modlm.data import ProteinTokenizer

tok = ProteinTokenizer()
ids = tok.encode("m k t <mask> a", add_bos=True, add_eos=True)
# [0, 15, 13, 21, 4, 5, 2]

seq = tok.decode(ids, skip_special_tokens=True)  # "MKTA"
```