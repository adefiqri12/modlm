import pytest
import torch

from modlm.blocks import (
    MLP,
    BaseAttention,
    BaseMLP,
    BaseTransformer,
    LlamaBlock,
    LlamaGQAttention,
    MultiheadAttention,
    RawLayerNorm,
    RMSNorm,
    SwiGLUMLP,
    TransformerBlock,
    RotaryEmbedding,
    apply_rope,
)


def test_normalization_layers_shape_and_dtype():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32, dtype=torch.float32)

    rms = RMSNorm(dim=32)
    out_rms = rms(x)
    assert out_rms.shape == x.shape
    assert out_rms.dtype == x.dtype
    assert torch.isfinite(out_rms).all()

    ln = RawLayerNorm(dim=32)
    out_ln = ln(x)
    assert out_ln.shape == x.shape
    assert out_ln.dtype == x.dtype
    assert torch.isfinite(out_ln).all()
    assert torch.allclose(out_ln.mean(dim=-1), torch.zeros(2, 6), atol=1e-5)


def test_mlp_shape_and_dtype():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32, dtype=torch.float32)
    mlp = MLP(n_embd=32, dropout=0.0)
    out = mlp(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert torch.isfinite(out).all()


def test_swiglu_mlp_shape_and_dtype():
    torch.manual_seed(0)
    x = torch.randn(2, 6, 32, dtype=torch.float32)
    mlp = SwiGLUMLP(n_embd=32, dropout=0.0)
    assert mlp.c_fc.out_features == 128
    assert mlp.c_fc.out_features % 64 == 0
    out = mlp(x)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert torch.isfinite(out).all()


def test_swiglu_mlp_hidden_dim_guards():
    torch.manual_seed(0)
    mlp = SwiGLUMLP(n_embd=32, dropout=0.0, multiple_of=128)
    assert mlp.c_fc.out_features == 128

    with pytest.raises(AssertionError):
        SwiGLUMLP(n_embd=32, hidden_mult=0.01)

    with pytest.raises(AssertionError):
        SwiGLUMLP(n_embd=32, hidden_mult=0.0)

    with pytest.raises(AssertionError):
        SwiGLUMLP(n_embd=32, multiple_of=0)


def test_mlp_base_and_subclass():
    torch.manual_seed(0)
    with pytest.raises(TypeError):
        BaseMLP(n_embd=32)

    assert isinstance(MLP(n_embd=32, dropout=0.0), BaseMLP)
    assert isinstance(SwiGLUMLP(n_embd=32, dropout=0.0), BaseMLP)


def test_apply_rope_shape_and_norm_preservation():
    torch.manual_seed(0)
    B, n_head, T, head_dim = 2, 2, 6, 16
    x = torch.randn(B, n_head, T, head_dim)
    angles = torch.randn(1, 1, T, head_dim // 2)
    cos = torch.cos(angles)
    sin = torch.sin(angles)

    out = apply_rope(x, cos, sin)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert torch.allclose(out.norm(dim=-1), x.norm(dim=-1), atol=1e-5)


def test_multihead_attention_shapes_and_cache():
    torch.manual_seed(0)
    B, T, C = 2, 8, 32
    x = torch.randn(B, T, C)
    attn_mask = torch.ones(B, T, dtype=torch.bool)
    attn_mask[:, -2:] = False

    attn_causal = MultiheadAttention(n_embd=C, n_head=2, block_size=16, dropout=0.0, causal=True)
    y, kv = attn_causal(x, attention_mask=attn_mask, use_cache=False)
    assert y.shape == (B, T, C)
    assert y.dtype == x.dtype
    assert kv is None

    y_cached, kv_cached = attn_causal(x, use_cache=True)
    assert y_cached.shape == (B, T, C)
    assert kv_cached is not None
    assert kv_cached[0].shape == (B, 2, T, C // 2)
    assert kv_cached[1].shape == (B, 2, T, C // 2)

    attn_bidir = MultiheadAttention(n_embd=C, n_head=2, block_size=16, dropout=0.0, causal=False)
    y_bi, kv_bi = attn_bidir(x, attention_mask=attn_mask, use_cache=False)
    assert y_bi.shape == (B, T, C)
    assert y_bi.dtype == x.dtype
    assert kv_bi is None


def test_kv_cache_rejected_when_non_causal():
    torch.manual_seed(0)
    B, T, C = 2, 8, 32
    x = torch.randn(B, T, C)
    attn_bidir = MultiheadAttention(n_embd=C, n_head=2, block_size=16, dropout=0.0, causal=False)

    with pytest.raises(AssertionError, match="KV cache is only valid when causal=True"):
        attn_bidir(x, use_cache=True)

    past_kv = (torch.randn(B, 2, T, C // 2), torch.randn(B, 2, T, C // 2))
    with pytest.raises(AssertionError, match="KV cache is only valid when causal=True"):
        attn_bidir(x, past_kv=past_kv)


def test_transformer_block_shape_and_dtype():
    torch.manual_seed(0)
    B, T, C = 2, 8, 32
    x = torch.randn(B, T, C)

    for causal in (True, False):
        block = TransformerBlock(n_embd=C, n_head=2, block_size=16, dropout=0.0, causal=causal)
        out, kv = block(x, use_cache=False)
        assert out.shape == (B, T, C)
        assert out.dtype == x.dtype
        assert kv is None


def test_causality_invariant():
    torch.manual_seed(42)
    B, T, C = 1, 8, 32
    x = torch.randn(B, T, C)
    x_future_changed = x.clone()
    x_future_changed[:, 5, :] += torch.randn(B, C) * 5.0

    # Causal=True: changing token at t=5 must NOT affect outputs at t < 5
    attn_causal = MultiheadAttention(n_embd=C, n_head=2, block_size=16, dropout=0.0, causal=True)
    attn_causal.eval()
    y1, _ = attn_causal(x)
    y2, _ = attn_causal(x_future_changed)
    assert torch.allclose(y1[:, :5, :], y2[:, :5, :], atol=1e-6)
    assert not torch.allclose(y1[:, 5:, :], y2[:, 5:, :], atol=1e-6)

    block_causal = TransformerBlock(n_embd=C, n_head=2, block_size=16, dropout=0.0, causal=True)
    block_causal.eval()
    b1, _ = block_causal(x)
    b2, _ = block_causal(x_future_changed)
    assert torch.allclose(b1[:, :5, :], b2[:, :5, :], atol=1e-6)
    assert not torch.allclose(b1[:, 5:, :], b2[:, 5:, :], atol=1e-6)

    # Causal=False: changing token at t=5 MUST affect earlier positions
    attn_bidir = MultiheadAttention(n_embd=C, n_head=2, block_size=16, dropout=0.0, causal=False)
    attn_bidir.eval()
    yb1, _ = attn_bidir(x)
    yb2, _ = attn_bidir(x_future_changed)
    assert not torch.allclose(yb1[:, :5, :], yb2[:, :5, :], atol=1e-6)

    block_bidir = TransformerBlock(n_embd=C, n_head=2, block_size=16, dropout=0.0, causal=False)
    block_bidir.eval()
    bb1, _ = block_bidir(x)
    bb2, _ = block_bidir(x_future_changed)
    assert not torch.allclose(bb1[:, :5, :], bb2[:, :5, :], atol=1e-6)


def test_base_attention_and_transformer_inheritance():
    torch.manual_seed(0)
    with pytest.raises(TypeError):
        BaseAttention(n_embd=32, n_head=2, block_size=16)

    with pytest.raises(TypeError):
        BaseTransformer(n_embd=32, n_head=2, block_size=16)

    attn = MultiheadAttention(n_embd=32, n_head=2, block_size=16, dropout=0.0, causal=True)
    block = TransformerBlock(n_embd=32, n_head=2, block_size=16, dropout=0.0, causal=True)
    assert isinstance(attn, BaseAttention)
    assert isinstance(block, BaseTransformer)


def test_custom_attention_and_transformer_subclass():
    torch.manual_seed(0)

    class CustomAttention(BaseAttention):
        def __init__(self, n_embd, n_head, block_size, dropout=0.0, causal=True):
            super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal)
            self.qkv = torch.nn.Linear(n_embd, 3 * n_embd, bias=False)
            self.proj = torch.nn.Linear(n_embd, n_embd, bias=False)

        def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
            self._validate_inputs(x, past_kv=past_kv, use_cache=use_cache)
            B, T, C = x.shape
            q, k, v = self.qkv(x).split(C, dim=2)
            q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
            k, v, present_kv, past_len, total_len = self._update_kv_cache(
                k, v, past_kv=past_kv, use_cache=use_cache
            )
            attn_mask, valid_queries, use_is_causal = self._prepare_attn_mask(
                attention_mask, B, T, past_len, total_len, x.device
            )
            y = self._attend(
                q, k, v, attn_mask=attn_mask, valid_queries=valid_queries, use_is_causal=use_is_causal
            )
            y = y.transpose(1, 2).contiguous().view(B, T, C)
            return self.resid_dropout(self.proj(y)), present_kv

    class CustomBlock(BaseTransformer):
        def __init__(self, n_embd, n_head, block_size, dropout=0.0, causal=True):
            super().__init__(n_embd, n_head, block_size, dropout=dropout, causal=causal)
            self.attn = CustomAttention(n_embd, n_head, block_size, dropout=dropout, causal=causal)

        def forward(self, x, attention_mask=None, past_kv=None, use_cache=False, rotary_pos_emb=None):
            attn_out, present_kv = self.attn(
                x, attention_mask=attention_mask, past_kv=past_kv, use_cache=use_cache
            )
            return x + attn_out, present_kv

    x = torch.randn(2, 6, 32)
    block = CustomBlock(n_embd=32, n_head=2, block_size=16, dropout=0.0, causal=True)
    out, kv = block(x, use_cache=True)
    assert out.shape == x.shape
    assert out.dtype == x.dtype
    assert torch.isfinite(out).all()
    assert kv is not None and kv[0].shape == (2, 2, 6, 16)


def test_llama_block_shape_gqa_cache_and_causality():
    torch.manual_seed(0)
    B, T, C = 2, 8, 32
    n_head, n_kv_head = 4, 2
    head_dim = C // n_head
    x = torch.randn(B, T, C)
    angles = torch.randn(1, 1, T, head_dim // 2)
    rope = (torch.cos(angles), torch.sin(angles))

    block = LlamaBlock(
        n_embd=C,
        n_head=n_head,
        n_kv_head=n_kv_head,
        block_size=16,
        dropout=0.0,
        causal=True,
    )
    assert isinstance(block, BaseTransformer)
    assert isinstance(block.attn, LlamaGQAttention)

    out, kv = block(x, use_cache=True, rotary_pos_emb=rope)
    assert out.shape == (B, T, C)
    assert out.dtype == x.dtype
    assert torch.isfinite(out).all()
    assert kv is not None
    assert kv[0].shape == (B, n_kv_head, T, head_dim)
    assert kv[1].shape == (B, n_kv_head, T, head_dim)

    x_future_changed = x.clone()
    x_future_changed[:, 5, :] += torch.randn(B, C) * 5.0
    out_future, _ = block(x_future_changed, rotary_pos_emb=rope)
    assert torch.allclose(out[:, :5, :], out_future[:, :5, :], atol=1e-6)
    assert not torch.allclose(out[:, 5:, :], out_future[:, 5:, :], atol=1e-6)


def test_rotary_embedding_keeps_fp32_buffers_under_half_cast():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=16, block_size=32)
    assert rope.cos_cached.dtype == torch.float32
    assert rope.sin_cached.dtype == torch.float32

    rope_bf16 = rope.to(torch.bfloat16)
    assert rope_bf16.cos_cached.dtype == torch.float32
    assert rope_bf16.sin_cached.dtype == torch.float32

    rope_fp16 = rope.to(torch.float16)
    assert rope_fp16.cos_cached.dtype == torch.float32
    assert rope_fp16.sin_cached.dtype == torch.float32


def test_rotary_embedding_rejects_out_of_bounds_position_ids():
    torch.manual_seed(0)
    rope = RotaryEmbedding(head_dim=16, block_size=32)

    with pytest.raises(AssertionError, match="position_ids must be in"):
        rope(2, position_ids=torch.tensor([[0, 32]]))

    with pytest.raises(AssertionError, match="position_ids must be in"):
        rope(2, position_ids=torch.tensor([[-1, 1]]))


def test_causal_attention_has_no_static_bias_buffer():
    torch.manual_seed(0)
    attn = MultiheadAttention(n_embd=32, n_head=2, block_size=8192, dropout=0.0, causal=True)
    assert "bias" not in attn._buffers

