import math

import torch

from modlm.architectures import GPT2
from modlm.data import CHAT_SPECIAL_TOKENS, END_OF_TURN_TOKEN, EOS_TOKEN, BPETokenizer, ChatSFTLoader
from modlm.training import (
    RawAdamW,
    estimate_loss_chat,
    generate,
    generate_chat_reply,
    score_chat_responses,
)


def _make_chat_bpe():
    corpus = (
        "Hello! How can I help you today?\n"
        "What is the capital of France? Paris.\n"
    ) * 4
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=280, special_tokens=CHAT_SPECIAL_TOKENS)
    return tok


def test_estimate_loss_chat_and_score_chat_responses():
    torch.manual_seed(0)
    tok = _make_chat_bpe()
    examples = [
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ],
        [
            {"role": "user", "content": "Capital of France?"},
            {"role": "assistant", "content": "Paris."},
        ],
    ]
    train_loader = ChatSFTLoader(examples, tok, block_size=48, batch_size=2, device="cpu")
    val_loader = ChatSFTLoader(examples, tok, block_size=48, batch_size=2, device="cpu")
    model = GPT2(
        vocab_size=tok.vocab_size,
        block_size=48,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    opt = RawAdamW(model.parameters(), lr=1e-2, weight_decay=0.1)
    xb, yb = train_loader.get_batch()
    opt.zero_grad()
    _, loss = model(xb, targets=yb)
    loss.backward()
    opt.step()

    metrics = estimate_loss_chat(model, {"train": train_loader, "val": val_loader}, eval_iters=2)
    assert set(metrics.keys()) == {"train", "val", "train_acc", "val_acc"}
    assert math.isfinite(metrics["train"]) and metrics["train"] > 0.0
    assert math.isfinite(metrics["val"]) and metrics["val"] > 0.0
    assert 0.0 <= metrics["train_acc"] <= 1.0
    assert 0.0 <= metrics["val_acc"] <= 1.0

    scores = score_chat_responses(
        [
            {"reply": "Paris is the capital.", "stopped_on_eos": True},
            {"reply": "", "stopped_on_eos": False},
        ],
        references=["Paris", "Hello"],
        reference_text="Paris is the capital of France.",
    )
    assert scores["eos_rate"] == 50.0
    assert scores["non_empty_rate"] == 50.0
    assert scores["repetition_rate"] == 0.0
    assert scores["avg_reply_words"] == 2.0
    assert scores["real_word_rate"] == 100.0
    assert scores["keyword_acc"] == 50.0
    assert 0.0 < scores["token_f1"] < 100.0

    loop_scores = score_chat_responses(
        [{"reply": "the capital of the capital of the capital of", "stopped_on_eos": False}]
    )
    assert loop_scores["repetition_rate"] > 50.0


def test_generate_chat_reply_stops_on_eos():
    torch.manual_seed(0)
    tok = _make_chat_bpe()
    eot_id = tok.special_tokens[END_OF_TURN_TOKEN]
    eos_id = tok.special_tokens[EOS_TOKEN]
    model = GPT2(
        vocab_size=tok.vocab_size,
        block_size=48,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    # Bias ln_f + lm_head so the model immediately predicts END_OF_TURN_TOKEN
    with torch.no_grad():
        model.ln_f.bias.fill_(1.0)
        model.lm_head.weight.zero_()
        model.lm_head.weight[eot_id].fill_(10.0)

    res = generate_chat_reply(
        model,
        tok,
        [{"role": "user", "content": "Hi"}],
        max_new_tokens=20,
        temperature=1.0,
        top_k=5,
        device="cpu",
        return_meta=True,
    )
    assert res["stopped_on_eos"] is True
    assert res["num_tokens"] == 0
    assert res["reply"] == ""

    out = generate(
        model,
        tok,
        prompt="Hi",
        max_new_tokens=20,
        temperature=1.0,
        top_k=5,
        device="cpu",
        eos_token_id=eot_id,
    )
    assert out == f"Hi{END_OF_TURN_TOKEN}"
