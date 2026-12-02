import torch

from modlm.data import (
    ASSISTANT_TOKEN,
    CHAT_SPECIAL_TOKENS,
    EOT_TOKEN,
    PAD_TOKEN,
    USER_TOKEN,
    ByteBPE,
    ChatSFTLoader,
    encode_chat_example,
    format_chat_prompt,
    format_dolly_messages,
)


def _make_chat_bpe():
    corpus = (
        "Hello! How can I help you today?\n"
        "What is the capital of France? Paris is the capital of France.\n"
        "Summarize the context clearly and concisely.\n"
    ) * 4
    tok = ByteBPE()
    tok.train(corpus, vocab_size=300, special_tokens=CHAT_SPECIAL_TOKENS)
    return tok


def test_format_dolly_messages_and_prompt_roundtrip():
    torch.manual_seed(0)
    tok = _make_chat_bpe()

    row_no_ctx = {
        "instruction": "What is 2 + 2?",
        "context": "",
        "response": "4",
        "category": "open_qa",
    }
    msgs = format_dolly_messages(row_no_ctx)
    assert msgs == [
        {"role": "user", "content": "What is 2 + 2?"},
        {"role": "assistant", "content": "4"},
    ]

    row_with_ctx = {
        "instruction": "Summarize this.",
        "context": "Paris is in France.",
        "response": "Paris is a French city.",
    }
    msgs_ctx = format_dolly_messages(row_with_ctx)
    assert "Context:\nParis is in France." in msgs_ctx[0]["content"]

    prompt = format_chat_prompt(msgs[:1], add_generation_prompt=True)
    assert prompt == f"{USER_TOKEN}\nWhat is 2 + 2?{EOT_TOKEN}\n{ASSISTANT_TOKEN}\n"
    assert tok.decode(tok.encode(prompt)) == prompt


def test_encode_chat_example_masks_prompt_and_keeps_eot_in_loss():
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

    eot_id = tok.special_tokens[EOT_TOKEN]
    assert y[-1].item() == eot_id

    prompt_ids = tok.encode(format_chat_prompt(msgs[:1], add_generation_prompt=True))
    prompt_len = len(prompt_ids)
    assert (y[: prompt_len - 1] == -100).all()
    assert (y[prompt_len - 1 :] != -100).all()

    reply_tokens = y[prompt_len - 1 :].tolist()
    assert tok.decode(reply_tokens) == f"Hello!{EOT_TOKEN}"


def test_encode_chat_example_truncation_preserves_eot():
    torch.manual_seed(0)
    tok = _make_chat_bpe()
    msgs = [
        {"role": "user", "content": "Tell me a very long story about Paris and France."},
        {"role": "assistant", "content": "Once upon a time in Paris, " * 20},
    ]
    x, y = encode_chat_example(msgs, tok, block_size=32)

    assert x.shape == (32,)
    assert y.shape == (32,)
    assert y[-1].item() == tok.special_tokens[EOT_TOKEN]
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

