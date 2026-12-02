import torch

from modlm.data import FastProteinMLMLoader, ProteinTokenizer, get_batch


def test_get_batch_shapes_dtypes_and_shift():
    torch.manual_seed(0)
    train_data = torch.arange(0, 100, dtype=torch.long)
    val_data = torch.arange(100, 200, dtype=torch.long)

    x, y = get_batch("train", train_data, val_data, device="cpu", batch_size=4, block_size=16)
    assert x.shape == (4, 16)
    assert y.shape == (4, 16)
    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y, x + 1)

    xv, yv = get_batch("val", train_data, val_data, device="cpu", batch_size=4, block_size=16)
    assert xv.min().item() >= 100
    assert torch.equal(yv, xv + 1)


def test_fast_protein_mlm_loader_batches_padding_and_masks():
    torch.manual_seed(0)
    tok = ProteinTokenizer()
    sequences = [
        "MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSH",
        "ACDEFGHIKLMNPQRSTVWY",
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK",
        "GAVLIFWPSTCMNQYDEKRH",
        "MVHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAV",
        "ACDEFGHIKL",
    ]
    loader = FastProteinMLMLoader(
        sequences=sequences,
        tokenizer=tok,
        batch_size=4,
        block_size=64,
        mask_prob=0.25,
        pool_batches=2,
        bucket_multiple=16,
        device="cpu",
    )

    x, y, attention_mask = loader.get_batch()
    assert x.shape[0] == 4
    assert y.shape == x.shape
    assert attention_mask.shape == x.shape
    assert x.shape[1] <= 64 and x.shape[1] % 16 == 0
    assert x.dtype == torch.long
    assert y.dtype == torch.long
    assert attention_mask.dtype == torch.bool

    pad_positions = ~attention_mask
    if pad_positions.any():
        assert (x[pad_positions] == tok.pad_token_id).all()
        assert (y[pad_positions] == -100).all()

    special_positions = x < len(tok.special_tokens)
    is_mask_token = x == tok.mask_token_id
    non_mask_specials = special_positions & ~is_mask_token
    assert (y[non_mask_specials] == -100).all()

    if is_mask_token.any():
        assert (y[is_mask_token] >= len(tok.special_tokens)).all()

