import torch

from modlm.data import (
    CHATML_END_TOKEN,
    CHATML_START_TOKEN,
    CHAT_SPECIAL_TOKENS,
    END_OF_TURN_TOKEN,
    PAD_TOKEN,
    START_OF_TURN_TOKEN,
    THINK_TOKEN,
    BPETokenizer,
    ChatSFTLoader,
    encode_chat_example,
    format_chat_messages,
    format_chat_prompt,
)


def _make_chat_bpe():
    corpus = (
        "Hello! How can I help you today?\n"
        "What is the capital of France? Paris is the capital of France.\n"
        "Summarize the context clearly and concisely.\n"
    ) * 4
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=300, special_tokens=CHAT_SPECIAL_TOKENS)
    return tok


def test_format_chat_messages_and_prompt_roundtrip():
    torch.manual_seed(0)
    tok = _make_chat_bpe()

    row_no_ctx = {
        "instruction": "What is 2 + 2?",
        "context": "",
        "response": "4",
        "category": "open_qa",
    }
    msgs = format_chat_messages(row_no_ctx)
    assert msgs == [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
    ]

    row_with_ctx = {
        "instruction": "Summarize this.",
        "context": "Paris is in France.",
        "response": "Paris is a French city.",
    }
    msgs_ctx = format_chat_messages(row_with_ctx)
    assert "Context:\nParis is in France." in msgs_ctx[0]["content"]

    prompt = format_chat_prompt(msgs[:1], add_generation_prompt=True)
    assert prompt == (
        f"{CHATML_START_TOKEN}user\nWhat is 2 + 2?{CHATML_END_TOKEN}\n"
        f"{CHATML_START_TOKEN}assistant\n"
    )
    assert tok.decode(tok.encode(prompt)) == prompt

    sys_prompt = format_chat_prompt(
        [{"role": "system", "content": "Be brief."}, *msgs[:1]],
        add_generation_prompt=True,
    )
    assert sys_prompt == (
        f"{CHATML_START_TOKEN}system\nBe brief.{CHATML_END_TOKEN}\n"
        f"{CHATML_START_TOKEN}user\nWhat is 2 + 2?{CHATML_END_TOKEN}\n"
        f"{CHATML_START_TOKEN}assistant\n"
    )

    turn_prompt = format_chat_prompt(
        msgs[:1], add_generation_prompt=True, template="turn"
    )
    assert turn_prompt == (
        f"{START_OF_TURN_TOKEN}user\nWhat is 2 + 2?{END_OF_TURN_TOKEN}\n"
        f"{START_OF_TURN_TOKEN}model\n"
    )


def test_format_chat_messages_accepts_instruct_and_qa_rows():
    assert format_chat_messages({"question": "What is 2 + 2?", "answer": "4"}) == [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
    ]

    msgs = format_chat_messages(
        {
            "prompt": "Summarize this.",
            "passage": "Paris is in France.",
            "completion": "Paris is a French city.",
        }
    )
    assert msgs[0]["content"] == "Summarize this.\n\nContext:\nParis is in France."
    assert msgs[1] == {"role": "assistant", "content": "Paris is a French city."}


def test_format_chat_messages_accepts_segmented_conversations():
    msgs = format_chat_messages(
        {
            "conversations": [
                {"from": "human", "value": "Hi"},
                {"from": "gpt", "value": "Hello!"},
            ]
        }
    )
    assert msgs == [
        {"role": "user", "content": "Hi"},
        {"role": "model", "content": "Hello!"},
    ]


def test_encode_chat_example_masks_prompt_and_keeps_eos_in_loss():
    torch.manual_seed(0)
    tok = _make_chat_bpe()
    msgs = [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello!"},
    ]
    x, y = encode_chat_example(msgs, tok, block_size=64)

    assert x.shape == y.shape
    assert x.dtype == torch.long
    assert y.dtype == torch.long

    eot_id = tok.special_tokens[CHATML_END_TOKEN]
    assert y[-1].item() == eot_id

    prompt_ids = tok.encode(format_chat_prompt(msgs[:1], add_generation_prompt=True))
    prompt_len = len(prompt_ids)
    assert (y[: prompt_len - 1] == -100).all()
    assert (y[prompt_len - 1 :] != -100).all()

    reply_tokens = y[prompt_len - 1 :].tolist()
    assert tok.decode(reply_tokens) == f"Hello!{CHATML_END_TOKEN}"


def test_encode_chat_example_think_token_opens_reasoning_block():
    torch.manual_seed(0)
    tok = _make_chat_bpe()
    msgs = [
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello!"},
    ]
    x, y = encode_chat_example(msgs, tok, block_size=64, think=True)

    think_id = tok.special_tokens[THINK_TOKEN]
    assert think_id in x.tolist()
    assert think_id not in y.tolist()

    prompt = format_chat_prompt(msgs[:1], add_generation_prompt=True, think=True)
    assert prompt.endswith(f"{CHATML_START_TOKEN}assistant\n{THINK_TOKEN}")
    prompt_len = len(tok.encode(prompt))
    assert (y[: prompt_len - 1] == -100).all()
    assert y[-1].item() == tok.special_tokens[CHATML_END_TOKEN]


def test_encode_chat_example_truncation_preserves_eos():
    torch.manual_seed(0)
    tok = _make_chat_bpe()
    msgs = [
        {"role": "user", "content": "Tell me a very long story about Paris and France."},
        {"role": "assistant", "content": "Once upon a time in Paris, " * 20},
    ]
    x, y = encode_chat_example(msgs, tok, block_size=32)

    assert x.shape == (32,)
    assert y.shape == (32,)
    assert y[-1].item() == tok.special_tokens[CHATML_END_TOKEN]
    assert (y != -100).any()


def test_chat_sft_loader_batches_and_padding():
    torch.manual_seed(0)
    tok = _make_chat_bpe()
    examples = [
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
        [
            {"role": "user", "content": "What is the capital of France?"},
            {"role": "assistant", "content": "Paris is the capital of France."},
        ],
    ]
    loader = ChatSFTLoader(examples, tok, block_size=64, batch_size=4, device="cpu")
    xb, yb = loader.get_batch()

    assert xb.shape[0] == 4
    assert yb.shape == xb.shape
    assert xb.dtype == torch.long
    assert yb.dtype == torch.long

    pad_id = tok.special_tokens[PAD_TOKEN]
    pad_mask = xb == pad_id
    if pad_mask.any():
        assert (yb[pad_mask] == -100).all()
    assert (yb != -100).any()

