import pytest
import torch

from modlm.blocks import (
    LearnedPositionalEmbedding,
    MultiheadAttention,
    RotaryEmbedding,
    TransformerBlock,
)


def test_rotary_embedding_shapes_and_buffers():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=16, block_size=32)

    cos, sin = rope(10)
    assert cos.shape == (1, 1, 10, 8)
    assert sin.shape == (1, 1, 10, 8)
    assert cos.dtype == torch.float32
    assert torch.isfinite(cos).all() and torch.isfinite(sin).all()

    # persistent=False keeps cached tables out of checkpoints
    assert rope.state_dict() == {}

    # past_len offset matches slicing full sequence
    cos_off, sin_off = rope(4, past_len=3)
    assert torch.allclose(cos_off, cos[:, :, 3:7, :])
    assert torch.allclose(sin_off, sin[:, :, 3:7, :])

    # custom position_ids
    pos_ids = torch.tensor([[0, 2, 5, 7], [1, 3, 4, 6]])
    cos_pos, sin_pos = rope(4, position_ids=pos_ids)
    assert cos_pos.shape == (2, 1, 4, 8)
    assert sin_pos.shape == (2, 1, 4, 8)
    assert torch.allclose(cos_pos[0, 0, 2], cos[0, 0, 5])

    with pytest.raises(AssertionError):
        RotaryEmbedding(head_dim=15, block_size=32)


def test_learned_positional_embedding_shapes_and_state_dict():
    torch.manual_seed(0)
    wpe = LearnedPositionalEmbedding(block_size=32, n_embd=24)

    out_1d = wpe(10)
    assert out_1d.shape == (10, 24)
    assert out_1d.dtype == torch.float32
    assert torch.isfinite(out_1d).all()

    out_off = wpe(4, past_len=3)
    assert torch.allclose(out_off, out_1d[3:7])

    pos_ids = torch.tensor([[0, 2, 5], [1, 3, 4]])
    out_2d = wpe(3, position_ids=pos_ids)
    assert out_2d.shape == (2, 3, 24)
    assert torch.allclose(out_2d[0, 2], out_1d[5])

    assert list(wpe.state_dict().keys()) == ["weight"]


def test_attention_and_block_with_rotary_pos_emb():
    torch.manual_seed(0)
    B, T, C, n_head, block_size = 2, 8, 32, 4, 16
    attn = MultiheadAttention(n_embd=C, n_head=n_head, block_size=block_size, dropout=0.0, causal=True)
    block = TransformerBlock(n_embd=C, n_head=n_head, block_size=block_size, dropout=0.0, causal=True)
    rope = RotaryEmbedding(head_dim=C // n_head, block_size=block_size)
    attn.eval()
    block.eval()

    x = torch.randn(B, T, C)
    with torch.no_grad():
        rotary = rope(T)
        y_full, _ = attn(x, rotary_pos_emb=rotary)
        assert y_full.shape == x.shape
        assert torch.isfinite(y_full).all()

        # Incremental KV-cache with RoPE matches full-sequence causal attention
        past_kv = None
        steps = []
        for t in range(T):
            rot_t = rope(1, past_len=t)
            y_t, past_kv = attn(x[:, t : t + 1], past_kv=past_kv, use_cache=True, rotary_pos_emb=rot_t)
            steps.append(y_t)
        y_cached = torch.cat(steps, dim=1)
        assert torch.allclose(y_cached, y_full, atol=1e-5, rtol=1e-4)

        b_out, _ = block(x, rotary_pos_emb=rotary)
        assert b_out.shape == x.shape
        assert torch.isfinite(b_out).all()

