import json
import re
from collections import Counter

import numpy as np

GPT2_SPLIT_PATTERN = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)

# GPT-2 pattern with the GPT-4 case-insensitive contraction tweak
GPT4_SPLIT_PATTERN = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+"""
)


class BPETokenizer:
    def __init__(self, pattern=GPT4_SPLIT_PATTERN):
        self.pattern = re.compile(pattern) if isinstance(pattern, str) else pattern
        self.merges = {}  # (int, int) -> int
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = {}  # str -> int
        self.inverse_special_tokens = {}  # int -> str

    @property
    def vocab_size(self):
        return len(self.vocab) + len(self.special_tokens)

    def register_special_tokens(self, special_tokens):
        """Register a dict of {token_str: token_id}."""
        self.special_tokens = dict(special_tokens)
        self.inverse_special_tokens = {idx: tok for tok, idx in self.special_tokens.items()}

    def _get_stats(self, ids, counts=None, weight=1):
        counts = {} if counts is None else counts
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + weight
        return counts

    def _merge(self, ids, pair, new_id):
        merged = []
        i = 0
        n = len(ids)
        while i < n:
            if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    def train(self, text, vocab_size=512, special_tokens=None):
        special_tokens = list(special_tokens) if special_tokens else []
        assert vocab_size >= 256 + len(special_tokens), (
            f"vocab_size must be at least {256 + len(special_tokens)}"
        )

        # Reset state
        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.special_tokens = {}
        self.inverse_special_tokens = {}

        num_merges = vocab_size - 256 - len(special_tokens)

        # 1. Strip out special tokens before counting chunks so BPE never merges them
        if special_tokens:
            special_pat = "(" + "|".join(re.escape(t) for t in sorted(special_tokens, key=len, reverse=True)) + ")"
            special_set = set(special_tokens)
            segments = [s for s in re.split(special_pat, text) if s and s not in special_set]
        else:
            segments = [text]

        # 2. Count unique chunks once (Counter speedup)
        chunk_counts = Counter()
        for seg in segments:
            chunk_counts.update(self.pattern.findall(seg))

        ids_chunks = [
            [list(chunk.encode("utf-8")), count]
            for chunk, count in chunk_counts.items()
        ]

        # 3. Learn merges weighted by chunk frequency
        for i in range(num_merges):
            stats = {}
            for ids, count in ids_chunks:
                if len(ids) >= 2:
                    self._get_stats(ids, stats, weight=count)

            if not stats:
                break

            top_pair = max(stats, key=stats.get)
            new_id = 256 + i

            for chunk in ids_chunks:
                if len(chunk[0]) >= 2:
                    chunk[0] = self._merge(chunk[0], top_pair, new_id)

            self.merges[top_pair] = new_id
            self.vocab[new_id] = self.vocab[top_pair[0]] + self.vocab[top_pair[1]]

        # 4. Assign contiguous IDs to special tokens right after the learned merges
        next_id = 256 + len(self.merges)
        self.register_special_tokens(
            {tok: next_id + idx for idx, tok in enumerate(special_tokens)}
        )

    def _encode_chunk(self, raw_bytes):
        ids = list(raw_bytes)
        while len(ids) >= 2:
            stats = self._get_stats(ids)
            pair = min(stats, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = self._merge(ids, pair, self.merges[pair])
        return ids

    def _encode_ordinary(self, text):
        ids = []
        for chunk in self.pattern.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def encode(self, text, allowed_special="all"):
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        else:
            raise ValueError(f"Unsupported allowed_special={allowed_special!r}")

        if not special:
            return self._encode_ordinary(text)

        # Match longest special tokens first to avoid prefix collisions
        special_pat = "(" + "|".join(re.escape(k) for k in sorted(special, key=len, reverse=True)) + ")"
        ids = []
        for part in re.split(special_pat, text):
            if not part:
                continue
            if part in special:
                ids.append(special[part])
            else:
                ids.extend(self._encode_ordinary(part))
        return ids

    def decode(self, ids):
        part_bytes = []
        for idx in ids:
            if idx in self.vocab:
                part_bytes.append(self.vocab[idx])
            elif idx in self.inverse_special_tokens:
                part_bytes.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"Invalid token id: {idx}")
        return b"".join(part_bytes).decode("utf-8", errors="replace")

    def save(self, path):
        data = {
            "pattern": self.pattern.pattern,
            "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()],
            "special_tokens": self.special_tokens,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tok = cls(pattern=data["pattern"])
        for p0, p1, idx in data["merges"]:
            tok.merges[(p0, p1)] = idx
            tok.vocab[idx] = tok.vocab[p0] + tok.vocab[p1]

        tok.register_special_tokens(data.get("special_tokens", {}))
        return tok


class ByteTokenizer:
    def __init__(self):
        self.vocab_size = 256
        self.bos_idx = 254
        self.eos_idx = 255
        self.bos_token_id = self.bos_idx
        self.eos_token_id = self.eos_idx
        self.dtype = np.uint8

    def encode(self, seqs, add_bos=False, add_eos=False, **kwargs):
        # seqs: list[str] -> list[{"input_ids": (T,)} uint8]
        total_outputs = []
        for text in seqs:
            text_byte = text.encode("utf-8")
            if add_bos:
                text_byte = bytes([self.bos_idx]) + text_byte
            if add_eos:
                text_byte = text_byte + bytes([self.eos_idx])
            text_byte = bytearray(text_byte)
            text_byte_ids = np.array(text_byte, dtype=self.dtype)
            total_outputs.append({"input_ids": text_byte_ids})
        return total_outputs

    def decode(self, tokens, **kwargs):
        # tokens: (T,) array or list[int] -> str
        if isinstance(tokens, np.ndarray):
            tokens = tokens.tolist()
        return bytearray(tokens).decode("utf-8", **kwargs)


class ProteinTokenizer:
    # 20 canonical amino acids + 6 ambiguous/rare IUPAC residues in UniProt/Swiss-Prot
    RESIDUES = (
        "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
        "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
        "X",  # Unknown / any amino acid
        "B",  # Aspartic acid or Asparagine (D/N)
        "Z",  # Glutamic acid or Glutamine (E/Q)
        "U",  # Selenocysteine
        "O",  # Pyrrolysine
        "J",  # Leucine or Isoleucine (L/I)
    )

    DEFAULT_SPECIAL_TOKENS = ("<bos>", "<pad>", "<eos>", "<unk>", "<mask>")

    def __init__(self, special_tokens=None):
        specials = list(special_tokens) if special_tokens is not None else list(self.DEFAULT_SPECIAL_TOKENS)

        # Register special tokens first (IDs 0..N-1), followed by amino acid residues
        self.special_tokens = {tok: idx for idx, tok in enumerate(specials)}
        self.inverse_special_tokens = {idx: tok for tok, idx in self.special_tokens.items()}

        offset = len(self.special_tokens)
        self.residue_to_id = {res: offset + idx for idx, res in enumerate(self.RESIDUES)}
        self.id_to_residue = {idx: res for res, idx in self.residue_to_id.items()}

        # Unified token -> id and id -> token maps
        self.vocab = {**self.special_tokens, **self.residue_to_id}
        self.inverse_vocab = {idx: tok for tok, idx in self.vocab.items()}

        # Convenience ID accessors
        self.bos_token_id = self.special_tokens.get("<bos>")
        self.pad_token_id = self.special_tokens.get("<pad>")
        self.eos_token_id = self.special_tokens.get("<eos>")
        self.unk_token_id = self.special_tokens.get("<unk>")
        self.mask_token_id = self.special_tokens.get("<mask>")

    @property
    def vocab_size(self):
        return len(self.vocab)

    def _encode_ordinary(self, text):
        ids = []
        unk_id = self.unk_token_id
        for ch in text:
            if ch.isspace():
                continue
            tok_id = self.residue_to_id.get(ch.upper(), unk_id)
            if tok_id is None:
                raise ValueError(f"Unknown residue {ch!r} and no '<unk>' token registered")
            ids.append(tok_id)
        return ids

    def encode(self, text, allowed_special="all", add_bos=False, add_eos=False):
        if allowed_special == "all":
            special = self.special_tokens
        elif allowed_special == "none":
            special = {}
        elif isinstance(allowed_special, set):
            special = {k: v for k, v in self.special_tokens.items() if k in allowed_special}
        else:
            raise ValueError(f"Unsupported allowed_special={allowed_special!r}")

        ids = []
        if add_bos:
            if self.bos_token_id is None:
                raise ValueError("add_bos=True requires '<bos>' in special_tokens")
            ids.append(self.bos_token_id)

        if not special:
            ids.extend(self._encode_ordinary(text))
        else:
            special_pat = "(" + "|".join(re.escape(k) for k in sorted(special, key=len, reverse=True)) + ")"
            for part in re.split(special_pat, text):
                if not part:
                    continue
                if part in special:
                    ids.append(special[part])
                else:
                    ids.extend(self._encode_ordinary(part))

        if add_eos:
            if self.eos_token_id is None:
                raise ValueError("add_eos=True requires '<eos>' in special_tokens")
            ids.append(self.eos_token_id)

        return ids

    def decode(self, ids, skip_special_tokens=False):
        tokens = []
        for idx in ids:
            if idx in self.inverse_special_tokens:
                if not skip_special_tokens:
                    tokens.append(self.inverse_special_tokens[idx])
            elif idx in self.id_to_residue:
                tokens.append(self.id_to_residue[idx])
            else:
                raise ValueError(f"Invalid token id: {idx}")
        return "".join(tokens)

    def save(self, path):
        data = {
            "special_tokens": list(self.special_tokens.keys()),
            "residues": list(self.RESIDUES),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(special_tokens=data.get("special_tokens"))

