import pytest
import torch

from modlm.architectures import GPT2


def test_gpt2_causal_forward_and_loss():
    torch.manual_seed(0)
    vocab_size = 64
    model = GPT2(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    x = torch.randint(0, vocab_size, (3, 12))
    y = torch.randint(0, vocab_size, (3, 12))

    logits, loss = model(x, targets=y)
    assert logits.shape == (3, 12, vocab_size)
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    logits_only, loss_none = model(x)
    assert logits_only.shape == (3, 12, vocab_size)
    assert loss_none is None


def test_gpt2_kv_cache_matches_full_forward():
    torch.manual_seed(7)
    vocab_size = 64
    model = GPT2(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    model.eval()

    idx = torch.randint(0, vocab_size, (2, 10))
    with torch.no_grad():
        full_logits, _ = model(idx)

        # Incremental token-by-token decoding with KV cache
        past_kvs = None
        step_logits = []
        for t in range(idx.size(1)):
            logits_t, _, past_kvs = model(
                idx[:, t : t + 1],
                past_kvs=past_kvs,
                use_cache=True,
            )
            step_logits.append(logits_t)

        cached_logits = torch.cat(step_logits, dim=1)
        assert cached_logits.shape == full_logits.shape
        assert torch.allclose(cached_logits, full_logits, atol=1e-5, rtol=1e-4)

        # Prefill 4 tokens, then decode remaining tokens with return_last_only=True
        prefill_logits, _, kv = model(idx[:, :4], use_cache=True)
        assert torch.allclose(prefill_logits, full_logits[:, :4, :], atol=1e-5, rtol=1e-4)
        for t in range(4, idx.size(1)):
            next_logits, _, kv = model(
                idx[:, t : t + 1],
                past_kvs=kv,
                use_cache=True,
                return_last_only=True,
            )
            assert next_logits.shape == (2, 1, vocab_size)
            assert torch.allclose(next_logits[:, 0, :], full_logits[:, t, :], atol=1e-5, rtol=1e-4)


def test_gpt2_bidirectional_mlm_forward_and_loss():
    torch.manual_seed(0)
    vocab_size = 64
    model = GPT2(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=False,
    )
    x = torch.randint(0, vocab_size, (3, 12))
    targets = torch.full_like(x, -100)
    targets[:, [2, 5, 9]] = x[:, [2, 5, 9]]
    attention_mask = torch.ones_like(x, dtype=torch.bool)
    attention_mask[:, -2:] = False

    logits, loss = model(x, targets=targets, attention_mask=attention_mask)
    assert logits.shape == (3, 12, vocab_size)
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    with pytest.raises(AssertionError):
        model(x, use_cache=True)


def test_gpt2_rope_forward_and_loss():
    torch.manual_seed(0)
    vocab_size = 64
    model = GPT2(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
        pos_emb="rope",
    )
    assert not hasattr(model, "wpe")
    assert hasattr(model, "rope")

    x = torch.randint(0, vocab_size, (3, 12))
    y = torch.randint(0, vocab_size, (3, 12))
    logits, loss = model(x, targets=y)
    assert logits.shape == (3, 12, vocab_size)
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    pos_ids = torch.arange(12).unsqueeze(0).expand(3, 12)
    logits_pos, _ = model(x, position_ids=pos_ids)
    assert torch.allclose(logits_pos, logits, atol=1e-5, rtol=1e-4)


def test_gpt2_rope_kv_cache_matches_full_forward():
    torch.manual_seed(7)
    vocab_size = 64
    model = GPT2(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
        pos_emb="rope",
    )
    model.eval()

    idx = torch.randint(0, vocab_size, (2, 10))
    with torch.no_grad():
        full_logits, _ = model(idx)

        past_kvs = None
        step_logits = []
        for t in range(idx.size(1)):
            logits_t, _, past_kvs = model(
                idx[:, t : t + 1],
                past_kvs=past_kvs,
                use_cache=True,
            )
            step_logits.append(logits_t)

        cached_logits = torch.cat(step_logits, dim=1)
        assert cached_logits.shape == full_logits.shape
        assert torch.allclose(cached_logits, full_logits, atol=1e-5, rtol=1e-4)

