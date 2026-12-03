import pytest
import torch
import torch.nn as nn

from modlm.architectures import ByteHNetGPT2, HNetForCausalLM, Llama3Backbone
from modlm.blocks import CausalGRUStack
from modlm.training.generate import generate, stream_generate


class _DummyByteTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="replace")


def test_hnet_gpt2_backbone_forward_and_gradients():
    torch.manual_seed(0)
    model = ByteHNetGPT2(
        vocab_size=64,
        byte_block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        stage_dims=(16,),
        stage_ratios=(2.0,),
        outer_layers=1,
        dropout=0.0,
    )
    assert model.block_size == 32
    assert isinstance(model.hnet.main_net.ln_f, nn.Identity)
    assert torch.allclose(model.hnet.chunker.w_q.weight, torch.eye(16))
    assert torch.allclose(model.hnet.chunker.w_k.weight, torch.eye(16))

    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 12, 64)
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()
    for name, p in model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"


def test_hnet_llama3_backbone_forward_and_loss():
    torch.manual_seed(0)
    backbone = Llama3Backbone(
        block_size=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_embd=32,
        dropout=0.0,
        causal=True,
        mlp_multiple_of=8,
        final_norm=False,
    )
    model = HNetForCausalLM(
        vocab_size=64,
        block_size=32,
        main_net=backbone,
        stage_dims=(16,),
        stage_ratios=(2.0,),
        outer_layers=1,
        dropout=0.0,
    )
    x = torch.randint(0, 64, (2, 12))
    y = torch.randint(0, 64, (2, 12))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 12, 64)
    assert torch.isfinite(loss)


def test_hnet_gru_backbone_without_attention_mask():
    torch.manual_seed(0)
    backbone = CausalGRUStack(d_model=24, n_layer=2, dropout=0.0)
    model = HNetForCausalLM(
        vocab_size=64,
        block_size=32,
        main_net=backbone,
        stage_dims=(16,),
        stage_ratios=(2.0,),
        outer_layers=1,
        dropout=0.0,
    )
    x = torch.randint(0, 64, (2, 10))
    y = torch.randint(0, 64, (2, 10))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 10, 64)
    assert torch.isfinite(loss)


def test_hnet_two_stage_and_causal_assertion():
    torch.manual_seed(0)
    model = HNetForCausalLM(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        stage_dims=(16, 24),
        stage_ratios=(2.0, 2.0),
        outer_layers=1,
        dropout=0.0,
    )
    x = torch.randint(0, 64, (2, 16))
    y = torch.randint(0, 64, (2, 16))
    logits, loss = model(x, targets=y)
    assert logits.shape == (2, 16, 64)
    assert torch.isfinite(loss)

    with pytest.raises(AssertionError):
        HNetForCausalLM(vocab_size=64, block_size=32, causal=False)


def test_hnet_kv_cache_matches_full_forward():
    torch.manual_seed(7)
    model = HNetForCausalLM(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        stage_dims=(16,),
        stage_ratios=(2.0,),
        outer_layers=1,
        dropout=0.0,
        pos_emb="rope",
    )
    model.eval()

    idx = torch.randint(0, 64, (1, 10))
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
        assert torch.allclose(cached_logits, full_logits, atol=1e-4, rtol=1e-4)


def test_hnet_generate_and_stream_generate():
    torch.manual_seed(0)
    model = HNetForCausalLM(
        vocab_size=256,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        stage_dims=(16,),
        stage_ratios=(2.0,),
        outer_layers=1,
        dropout=0.0,
    )
    tok = _DummyByteTokenizer()
    out = generate(model, tok, "hi", max_new_tokens=5, top_k=5)
    assert isinstance(out, str) and len(out) >= 2
    stream_generate(model, tok, "hi", max_new_tokens=5, top_k=5)


def test_hnet_stage_lr_multipliers():
    torch.manual_seed(0)
    model = HNetForCausalLM(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        stage_dims=(16,),
        stage_ratios=(2.0,),
        outer_layers=1,
        dropout=0.0,
    )
    groups = model.get_param_groups(base_lr=1e-3, stage_lr_multipliers=(2.0, 0.5))
    lrs = {g["lr"] for g in groups}
    assert lrs == {2e-3, 5e-4}
    grouped_params = [p for g in groups for p in g["params"]]
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    assert len(grouped_params) == len(trainable_params)

