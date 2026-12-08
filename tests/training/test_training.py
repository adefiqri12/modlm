import math

import torch

from modlm.architectures import GPT2
from modlm.data import BPETokenizer, FastProteinMLMLoader, ProteinTokenizer, get_batch
from modlm.training import (
    RawAdamW,
    estimate_loss_causal,
    estimate_loss_mlm,
    generate,
    preview_mlm_reconstruction,
)


def _make_tiny_bpe():
    corpus = (
        "To be, or not to be, that is the question.\n"
        "Whether 'tis nobler in the mind to suffer.\n"
        "<|endoftext|>\n"
        "To sleep, perchance to dream.\n"
    ) * 4
    tok = BPETokenizer()
    tok.train(corpus, vocab_size=280, special_tokens=["<|endoftext|>"])
    return tok


def test_generate_output_length_and_valid_tokens():
    torch.manual_seed(123)
    tok = _make_tiny_bpe()
    model = GPT2(
        vocab_size=tok.vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    prompt = "To be"
    prompt_ids = tok.encode(prompt)
    out_text = generate(
        model,
        tok,
        prompt=prompt,
        max_new_tokens=8,
        temperature=1.0,
        top_k=10,
        device="cpu",
    )
    assert isinstance(out_text, str)
    assert out_text.startswith(prompt)
    out_ids = tok.encode(out_text)
    assert len(out_ids) >= len(prompt_ids)
    assert all(0 <= tid < tok.vocab_size for tid in out_ids)


def test_raw_adamw_and_estimate_loss_causal():
    torch.manual_seed(0)
    vocab_size = 64
    model = GPT2(
        vocab_size=vocab_size,
        block_size=16,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    opt = RawAdamW(model.parameters(), lr=1e-2, weight_decay=0.1)

    train_data = torch.randint(0, vocab_size, (200,))
    val_data = torch.randint(0, vocab_size, (200,))

    initial_weight = model.blocks[0].attn.c_attn.weight.detach().clone()
    xb, yb = get_batch("train", train_data, val_data, device="cpu", batch_size=4, block_size=16)
    opt.zero_grad()
    _, loss = model(xb, targets=yb)
    loss.backward()
    opt.step()

    assert not torch.equal(model.blocks[0].attn.c_attn.weight.detach(), initial_weight)

    losses = estimate_loss_causal(
        model,
        train_data=train_data,
        val_data=val_data,
        device="cpu",
        eval_iters=2,
        batch_size=4,
        block_size=16,
    )
    assert set(losses.keys()) == {"train", "val"}
    assert math.isfinite(losses["train"]) and losses["train"] > 0.0
    assert math.isfinite(losses["val"]) and losses["val"] > 0.0


def test_estimate_loss_mlm_and_preview_reconstruction():
    torch.manual_seed(0)
    tok = ProteinTokenizer()
    sequences = [
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH",
        "ACDEFGHIKLMNPQRSTVWY",
        "GAVLIFWPSTCMNQYDEKRH",
        "MKTAYIAKQRQISFVKSHFSRQ",
    ]
    train_loader = FastProteinMLMLoader(
        sequences=sequences,
        tokenizer=tok,
        batch_size=2,
        block_size=64,
        mask_prob=0.25,
        pool_batches=2,
        bucket_multiple=16,
        device="cpu",
    )
    val_loader = FastProteinMLMLoader(
        sequences=sequences,
        tokenizer=tok,
        batch_size=2,
        block_size=64,
        mask_prob=0.25,
        pool_batches=2,
        bucket_multiple=16,
        device="cpu",
    )
    model = GPT2(
        vocab_size=tok.vocab_size,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=False,
    )

    metrics = estimate_loss_mlm(
        model,
        loaders={"train": train_loader, "val": val_loader},
        eval_iters=2,
    )
    assert set(metrics.keys()) == {"train_loss", "train_acc", "val_loss", "val_acc"}
    assert math.isfinite(metrics["train_loss"]) and metrics["train_loss"] > 0.0
    assert math.isfinite(metrics["val_loss"]) and metrics["val_loss"] > 0.0
    assert 0.0 <= metrics["train_acc"] <= 1.0
    assert 0.0 <= metrics["val_acc"] <= 1.0

    preview = preview_mlm_reconstruction(model, tok, device="cpu", use_amp=False)
    assert isinstance(preview, str)
    assert "Masked:" in preview
    assert "Predicted:" in preview
    assert "Actual:" in preview

