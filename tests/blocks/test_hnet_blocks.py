import pytest
import torch

from modlm.blocks import (
    CausalGRUStack,
    ChunkLayer,
    DynamicChunker,
    DynamicDechunker,
    HNetStage,
    RMSNorm,
    compute_ratio_loss,
)


def test_dynamic_chunker_identity_init_and_cosine_distance():
    torch.manual_seed(0)
    chunker = DynamicChunker(d_model=8)
    assert torch.allclose(chunker.w_q.weight, torch.eye(8))
    assert torch.allclose(chunker.w_k.weight, torch.eye(8))
    assert getattr(chunker.w_q.weight, "_no_reinit", False) is True
    assert getattr(chunker.w_k.weight, "_no_reinit", False) is True

    x = torch.randn(2, 6, 8)
    p, b = chunker(x)
    assert p.shape == (2, 6)
    assert b.shape == (2, 6)
    assert torch.all(p[:, 0] == 1.0)
    assert torch.all(b[:, 0] == 1.0)

    x_norm = torch.nn.functional.normalize(x, dim=-1)
    expected_rest = 0.5 * (1.0 - (x_norm[:, 1:] * x_norm[:, :-1]).sum(dim=-1))
    assert torch.allclose(p[:, 1:], expected_rest, atol=1e-6)


def test_dynamic_chunker_causal_invariance():
    torch.manual_seed(0)
    chunker = DynamicChunker(d_model=8)
    x = torch.randn(2, 8, 8)
    x_mod = x.clone()
    x_mod[:, 5:, :] = torch.randn(2, 3, 8)

    p1, b1 = chunker(x)
    p2, b2 = chunker(x_mod)
    assert torch.allclose(p1[:, :5], p2[:, :5], atol=1e-6)
    assert torch.equal(b1[:, :5], b2[:, :5])


def test_dynamic_chunker_left_and_right_padding():
    torch.manual_seed(0)
    chunker = DynamicChunker(d_model=8)
    x = torch.randn(2, 6, 8)

    # Row 0: right-padded; Row 1: left-padded
    valid_mask = torch.tensor([
        [True, True, True, True, False, False],
        [False, False, True, True, True, True],
    ])
    p, b = chunker(x, valid_mask=valid_mask)
    assert torch.all(p[0, 4:] == 0.0)
    assert torch.all(b[0, 4:] == 0.0)
    assert p[0, 0] == 1.0 and b[0, 0] == 1.0

    assert torch.all(p[1, :2] == 0.0)
    assert torch.all(b[1, :2] == 0.0)
    assert p[1, 2] == 1.0 and b[1, 2] == 1.0


def test_chunk_layer_vectorized_packing():
    torch.manual_seed(0)
    layer = ChunkLayer()
    x = torch.arange(2 * 5 * 4, dtype=torch.float32).reshape(2, 5, 4)
    p = torch.tensor([
        [1.0, 0.2, 0.8, 0.1, 0.9],
        [1.0, 0.1, 0.2, 0.7, 0.3],
    ])
    b = (p >= 0.5).float()

    x_chunks, p_chunks, chunk_mask = layer(x, p, b)
    assert x_chunks.shape == (2, 3, 4)
    assert p_chunks.shape == (2, 3)
    assert chunk_mask.dtype == torch.bool
    assert torch.equal(chunk_mask, torch.tensor([[True, True, True], [True, True, False]]))
    assert torch.allclose(x_chunks[0, 0], x[0, 0])
    assert torch.allclose(x_chunks[0, 1], x[0, 2])
    assert torch.allclose(x_chunks[0, 2], x[0, 4])
    assert torch.allclose(x_chunks[1, 0], x[1, 0])
    assert torch.allclose(x_chunks[1, 1], x[1, 3])
    assert torch.all(x_chunks[1, 2] == 0.0)

    # Empty selection edge case
    x_empty, p_empty, mask_empty = layer(x, torch.zeros_like(p), torch.zeros_like(b))
    assert x_empty.shape == (2, 0, 4)
    assert p_empty.shape == (2, 0)
    assert mask_empty.shape == (2, 0)


def test_dynamic_dechunker_fp32_and_ste_gradients():
    torch.manual_seed(0)
    dechunker = DynamicDechunker()
    z_hat = torch.randn(2, 3, 8, requires_grad=True)
    p_chunks = torch.tensor([[1.0, 0.6, 0.8], [1.0, 0.7, 0.0]], requires_grad=True)
    p_orig = torch.tensor(
        [[0.0, 1.0, 0.2, 0.6, 0.8], [1.0, 0.3, 0.7, 0.1, 0.2]],
        requires_grad=True,
    )
    b_orig = torch.tensor([[0.0, 1.0, 0.0, 1.0, 1.0], [1.0, 0.0, 1.0, 0.0, 0.0]])
    chunk_mask = torch.tensor([[True, True, True], [True, True, False]])

    out = dechunker(z_hat, p_chunks, p_orig, b_orig, chunk_mask=chunk_mask)
    assert out.shape == (2, 5, 8)
    assert out.dtype == torch.float32
    assert torch.isfinite(out).all()
    # Leading position in row 0 has cumsum(b) == 0 -> zeroed out
    assert torch.all(out[0, 0] == 0.0)

    out.sum().backward()
    assert z_hat.grad is not None and torch.isfinite(z_hat.grad).all()
    assert p_orig.grad is not None and torch.isfinite(p_orig.grad).all()


def test_compute_ratio_loss_bounds_and_validation():
    torch.manual_seed(0)
    p = torch.full((2, 8), 0.25)
    b = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * 2)
    loss = compute_ratio_loss(p, b, target_N=4.0)
    assert loss.ndim == 0
    assert torch.allclose(loss, torch.tensor(1.0), atol=1e-6)

    with pytest.raises(AssertionError):
        compute_ratio_loss(p, b, target_N=1.0)


def test_hnet_stage_uses_rmsnorm_and_zero_res_proj():
    torch.manual_seed(0)
    enc = CausalGRUStack(16, n_layer=1)
    main = CausalGRUStack(24, n_layer=1)
    dec = CausalGRUStack(16, n_layer=1)
    stage = HNetStage(enc, main, dec, d_outer=16, d_inner=24, target_N=2.0)

    assert isinstance(stage.enc_norm, RMSNorm)
    assert isinstance(stage.main_norm, RMSNorm)
    assert isinstance(stage.dec_norm, RMSNorm)
    assert torch.all(stage.res_proj.weight == 0.0)
    assert getattr(stage.res_proj.weight, "_no_reinit", False) is True

    x = torch.randn(2, 10, 16)
    out, r_loss = stage(x)
    assert out.shape == (2, 10, 16)
    assert r_loss.ndim == 0
    assert torch.isfinite(out).all() and torch.isfinite(r_loss)
