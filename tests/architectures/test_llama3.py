import pytest
import torch

from modlm.architectures import Llama3


def test_llama3_causal_forward_and_loss():
    torch.manual_seed(0)
    vocab_size = 64
    model = Llama3(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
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


def test_llama3_kv_cache_matches_full_forward():
    torch.manual_seed(7)
    vocab_size = 64
    model = Llama3(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    model.eval()

    idx = torch.randint(0, vocab_size, (2, 10))
    with torch.no_grad():
        full_logits, _ = model(idx)

        # Token-by-token decoding with KV cache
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

        # Prefill 4 tokens, then decode with return_last_only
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


def test_llama3_causal_invariant():
    torch.manual_seed(42)
    vocab_size = 64
    model = Llama3(
        vocab_size=vocab_size,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    model.eval()

    x = torch.randint(0, vocab_size, (1, 8))
    x_changed = x.clone()
    x_changed[:, 5:] = torch.randint(0, vocab_size, (1, 3))

    with torch.no_grad():
        out1, _ = model(x)
        out2, _ = model(x_changed)

    assert torch.allclose(out1[:, :5, :], out2[:, :5, :], atol=1e-6)
    assert not torch.allclose(out1[:, 5:, :], out2[:, 5:, :], atol=1e-6)


def test_llama3_invalid_config_raises():
    with pytest.raises(AssertionError):
        Llama3(vocab_size=64, n_head=4, n_kv_head=3, n_embd=32)

    with pytest.raises(AssertionError):
        Llama3(vocab_size=64, n_head=3, n_kv_head=1, n_embd=32)


def test_llama3_default_config_matches_8b():
    torch.manual_seed(0)
    with torch.device("meta"):
        model = Llama3()

    assert model.block_size == 8192
    assert model.blocks[0].mlp.c_fc.out_features == 14336  # type: ignore[attr-defined]
    assert model.wte.weight is not model.lm_head.weight
    assert model.lm_head.bias is None
    assert sum(p.numel() for p in model.parameters()) == 8_030_261_248


def test_llama3_tie_word_embeddings_option():
    torch.manual_seed(0)
    model = Llama3(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
        tie_word_embeddings=True,
    )
    assert model.wte.weight is model.lm_head.weight


def test_llama3_chunked_prefill_matches_full_forward():
    torch.manual_seed(0)
    vocab_size = 64
    model = Llama3(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    model.eval()

    idx = torch.randint(0, vocab_size, (2, 10))
    with torch.no_grad():
        full_logits, _ = model(idx)
        prefill_logits, _, kv = model(idx[:, :4], use_cache=True)
        chunk_logits, _, _ = model(idx[:, 4:], past_kvs=kv, use_cache=True)

    combined = torch.cat([prefill_logits, chunk_logits], dim=1)
    assert combined.shape == full_logits.shape
    assert torch.allclose(combined, full_logits, atol=1e-5, rtol=1e-4)


def test_llama3_padded_chunked_prefill_matches_full_forward():
    torch.manual_seed(0)
    vocab_size = 64
    model = Llama3(
        vocab_size=vocab_size,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
    )
    model.eval()

    idx = torch.randint(0, vocab_size, (2, 10))
    attention_mask = torch.ones(2, 10, dtype=torch.bool)
    attention_mask[:, -2:] = False

    with torch.no_grad():
        full_logits, _ = model(idx, attention_mask=attention_mask)
        prefill_logits, _, kv = model(
            idx[:, :4], attention_mask=attention_mask[:, :4], use_cache=True
        )
        chunk_logits, _, _ = model(
            idx[:, 4:], attention_mask=attention_mask, past_kvs=kv, use_cache=True
        )

    combined = torch.cat([prefill_logits, chunk_logits], dim=1)
    assert combined.shape == full_logits.shape
    assert torch.isfinite(combined).all()
    assert torch.allclose(combined, full_logits, atol=1e-5, rtol=1e-4)