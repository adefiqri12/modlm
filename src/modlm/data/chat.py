import json
import random
import urllib.request
from pathlib import Path

import torch

PAD_TOKEN = "<|pad|>"
START_OF_TURN_TOKEN = "<|turn>"
END_OF_TURN_TOKEN = "<turn|>"
EOS_TOKEN = "<|eos|>"
CHAT_SPECIAL_TOKENS = (PAD_TOKEN, START_OF_TURN_TOKEN, END_OF_TURN_TOKEN, EOS_TOKEN)

_ROLE_MAP = {
    "system": "system",
    "user": "user",
    "assistant": "model",
    "model": "model",
}


def _normalize_role(role):
    if role not in _ROLE_MAP:
        raise ValueError(f"Unsupported chat role: {role!r}")
    return _ROLE_MAP[role]

DOLLY_15K_URL = (
    "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl"
)


def format_dolly_messages(row):
    instruction = (row.get("instruction") or "").strip()
    context = (row.get("context") or "").strip()
    response = (row.get("response") or "").strip()
    if not instruction or not response:
        raise ValueError("Dolly row must contain non-empty 'instruction' and 'response'")

    user_content = f"{instruction}\n\nContext:\n{context}" if context else instruction
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": response},
    ]


def format_chat_prompt(messages, add_generation_prompt=True):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if not messages:
        raise ValueError("messages must be non-empty")

    parts = []
    for msg in messages:
        role = _normalize_role(msg.get("role"))
        content = (msg.get("content") or "").strip()
        parts.append(f"{START_OF_TURN_TOKEN}{role}\n{content}{END_OF_TURN_TOKEN}\n")

    if add_generation_prompt:
        parts.append(f"{START_OF_TURN_TOKEN}model\n")
    return "".join(parts)


def encode_chat_example(messages, tokenizer, block_size=256):
    for tok in (START_OF_TURN_TOKEN, END_OF_TURN_TOKEN):
        if tok not in tokenizer.special_tokens:
            raise ValueError(f"Tokenizer missing required special token {tok!r}")

    if not messages:
        raise ValueError("messages must be non-empty")

    eot_id = tokenizer.special_tokens[END_OF_TURN_TOKEN]
    full_ids = []
    full_labels = []

    for idx, msg in enumerate(messages):
        role = _normalize_role(msg.get("role"))
        content = (msg.get("content") or "").strip()
        if role in ("system", "user"):
            turn_ids = tokenizer.encode(f"{START_OF_TURN_TOKEN}{role}\n{content}{END_OF_TURN_TOKEN}\n")
            full_ids.extend(turn_ids)
            full_labels.extend([-100] * len(turn_ids))
        else:
            header_ids = tokenizer.encode(f"{START_OF_TURN_TOKEN}model\n")
            reply_ids = tokenizer.encode(f"{content}{END_OF_TURN_TOKEN}")
            full_ids.extend(header_ids)
            full_labels.extend([-100] * len(header_ids))
            full_ids.extend(reply_ids)
            full_labels.extend(reply_ids)
            if idx < len(messages) - 1:
                nl_ids = tokenizer.encode("\n")
                full_ids.extend(nl_ids)
                full_labels.extend([-100] * len(nl_ids))

    max_full_len = block_size + 1
    if len(full_ids) > max_full_len:
        reply_starts = [i for i, lbl in enumerate(full_labels) if lbl != -100]
        if not reply_starts:
            raise ValueError("Chat example has no assistant tokens to supervise")
        first_reply = reply_starts[0]
        min_reply_tokens = min(16, max_full_len // 2)

        if first_reply <= max_full_len - min_reply_tokens:
            full_ids = full_ids[: max_full_len - 1] + [eot_id]
            full_labels = full_labels[: max_full_len - 1] + [eot_id]
        else:
            header_tail = tokenizer.encode(f"{END_OF_TURN_TOKEN}\n{START_OF_TURN_TOKEN}model\n")
            prompt_budget = max(0, max_full_len - min_reply_tokens - len(header_tail))
            prompt_ids = full_ids[:prompt_budget] + header_tail
            prompt_labels = [-100] * len(prompt_ids)
            reply_budget = max_full_len - len(prompt_ids)
            reply_slice = full_ids[first_reply : first_reply + reply_budget - 1] + [eot_id]
            full_ids = prompt_ids + reply_slice
            full_labels = prompt_labels + reply_slice

    if len(full_ids) < 2:
        raise ValueError("Encoded chat example must have at least 2 tokens")

    x = torch.tensor(full_ids[:-1], dtype=torch.long)  # x: (T,)
    y = torch.tensor(full_labels[1:], dtype=torch.long)  # y: (T,)
    return x, y


class ChatSFTLoader:
    def __init__(self, examples, tokenizer, block_size=256, batch_size=32, device="cpu"):
        if PAD_TOKEN not in tokenizer.special_tokens:
            raise ValueError(f"Tokenizer missing required special token {PAD_TOKEN!r}")

        self.pad_id = tokenizer.special_tokens[PAD_TOKEN]
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.samples = [
            encode_chat_example(msgs, tokenizer, block_size=block_size)
            for msgs in examples
        ]
        if not self.samples:
            raise ValueError("ChatSFTLoader requires at least one valid example")

    def _collate(self, batch):
        max_len = min(max(x.size(0) for x, _ in batch), self.block_size)
        xb = torch.full((len(batch), max_len), self.pad_id, dtype=torch.long)
        yb = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            n = min(x.size(0), max_len)
            xb[i, :n] = x[:n]
            yb[i, :n] = y[:n]
        return xb.to(self.device), yb.to(self.device)

    def get_batch(self):
        ix = torch.randint(len(self.samples), (self.batch_size,))
        batch = [self.samples[int(i)] for i in ix]
        return self._collate(batch)

    def iter_batches(self, max_batches=None):
        count = 0
        for start in range(0, len(self.samples), self.batch_size):
            if max_batches is not None and count >= max_batches:
                break
            yield self._collate(self.samples[start : start + self.batch_size])
            count += 1


def load_dolly_15k(data_dir="datasets", val_ratio=0.05, seed=42):
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

    data_path = Path(data_dir) / "databricks-dolly-15k.jsonl"
    data_path.parent.mkdir(parents=True, exist_ok=True)
    if not data_path.exists():
        urllib.request.urlretrieve(DOLLY_15K_URL, data_path)

    examples = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if (row.get("instruction") or "").strip() and (row.get("response") or "").strip():
                examples.append(format_dolly_messages(row))

    rng = random.Random(seed)
    rng.shuffle(examples)
    val_size = max(1, int(len(examples) * val_ratio))
    return examples[val_size:], examples[:val_size]

