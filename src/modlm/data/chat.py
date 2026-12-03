import torch

PAD_TOKEN = "<|pad|>"
START_OF_TURN_TOKEN = "<|turn>"
END_OF_TURN_TOKEN = "<turn|>"
CHATML_START_TOKEN = "<|im_start|>"
CHATML_END_TOKEN = "<|im_end|>"
THINK_TOKEN = "<|think|>"
EOS_TOKEN = "<|eos|>"
CHATML_SPECIAL_TOKENS = (CHATML_START_TOKEN, CHATML_END_TOKEN, THINK_TOKEN)
CHAT_SPECIAL_TOKENS = (
    PAD_TOKEN,
    CHATML_START_TOKEN,
    CHATML_END_TOKEN,
    THINK_TOKEN,
    EOS_TOKEN,
    START_OF_TURN_TOKEN,
    END_OF_TURN_TOKEN,
)

_TEMPLATES = {
    "chatml": {"start": CHATML_START_TOKEN, "end": CHATML_END_TOKEN, "model": "assistant"},
    "turn": {"start": START_OF_TURN_TOKEN, "end": END_OF_TURN_TOKEN, "model": "model"},
}

_ROLE_MAP = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "model",
    "model": "model",
    "gpt": "model",
}

_INSTRUCTION_KEYS = ("instruction", "prompt", "question", "input")
_RESPONSE_KEYS = ("response", "answer", "output", "completion")
_CONTEXT_KEYS = ("context", "passage", "document")
_MESSAGE_KEYS = ("messages", "conversations", "conversation")


def _normalize_role(role):
    if role not in _ROLE_MAP:
        raise ValueError(f"Unsupported chat role: {role!r}")
    return _ROLE_MAP[role]


def _first_text(row, keys):
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _normalize_message_list(raw):
    messages = []
    for msg in raw:
        if not isinstance(msg, dict):
            raise ValueError("Each chat message must be a dict with 'role' and 'content'")
        role = msg.get("role", msg.get("from"))
        content = msg.get("content", msg.get("value"))
        if not isinstance(role, str) or not isinstance(content, str):
            raise ValueError("Chat messages require string 'role' and 'content'")
        messages.append(
            {"role": _normalize_role(role.strip().lower()), "content": content.strip()}
        )
    return messages


def _get_template(template):
    if template not in _TEMPLATES:
        raise ValueError(f"Unknown chat template {template!r}; choose from {sorted(_TEMPLATES)}")
    return _TEMPLATES[template]


def _role_text(role, tpl):
    return tpl["model"] if role == "model" else role


def _generation_header(tpl, think):
    # think=True appends <|think|> so the model opens a reasoning block immediately
    return f"{tpl['start']}{tpl['model']}\n{THINK_TOKEN if think else ''}"


def format_chat_messages(row, user_template="{instruction}\n\nContext:\n{context}"):
    # Rows that already carry a segmented conversation (OpenAI / ShareGPT style) pass through
    for key in _MESSAGE_KEYS:
        raw = row.get(key)
        if raw:
            messages = _normalize_message_list(raw)
            if messages:
                return messages

    instruction = _first_text(row, _INSTRUCTION_KEYS)
    response = _first_text(row, _RESPONSE_KEYS)
    if not instruction or not response:
        raise ValueError(
            "Row needs non-empty instruction/prompt/question and response/answer/output "
            "fields, or a 'messages' list"
        )

    context = _first_text(row, _CONTEXT_KEYS)
    user_content = user_template.format(instruction=instruction, context=context) if context else instruction
    return [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": response},
    ]


def format_chat_prompt(messages, add_generation_prompt=True, think=False, template="chatml"):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if not messages:
        raise ValueError("messages must be non-empty")

    tpl = _get_template(template)
    parts = []
    for msg in messages:
        role = _normalize_role(msg.get("role"))
        content = (msg.get("content") or "").strip()
        parts.append(f"{tpl['start']}{_role_text(role, tpl)}\n{content}{tpl['end']}\n")

    if add_generation_prompt:
        parts.append(_generation_header(tpl, think))
    return "".join(parts)


def encode_chat_example(messages, tokenizer, block_size=256, think=False, template="chatml"):
    tpl = _get_template(template)
    required = [tpl["start"], tpl["end"]]
    if think:
        required.append(THINK_TOKEN)
    for tok in required:
        if tok not in tokenizer.special_tokens:
            raise ValueError(f"Tokenizer missing required special token {tok!r}")

    if not messages:
        raise ValueError("messages must be non-empty")

    eot_id = tokenizer.special_tokens[tpl["end"]]
    full_ids = []
    full_labels = []

    for idx, msg in enumerate(messages):
        role = _normalize_role(msg.get("role"))
        content = (msg.get("content") or "").strip()
        if role in ("system", "user"):
            turn_ids = tokenizer.encode(
                f"{tpl['start']}{_role_text(role, tpl)}\n{content}{tpl['end']}\n"
            )
            full_ids.extend(turn_ids)
            full_labels.extend([-100] * len(turn_ids))
        else:
            header_ids = tokenizer.encode(_generation_header(tpl, think))
            reply_ids = tokenizer.encode(f"{content}{tpl['end']}")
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
            header_tail = tokenizer.encode(
                f"{tpl['end']}\n{_generation_header(tpl, think)}"
            )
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
    def __init__(
        self, examples, tokenizer, block_size=256, batch_size=32, device="cpu",
        think=False, template="chatml",
    ):
        if PAD_TOKEN not in tokenizer.special_tokens:
            raise ValueError(f"Tokenizer missing required special token {PAD_TOKEN!r}")

        self.pad_id = tokenizer.special_tokens[PAD_TOKEN]
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.samples = [
            encode_chat_example(
                msgs, tokenizer, block_size=block_size, think=think, template=template
            )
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

