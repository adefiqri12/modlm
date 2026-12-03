import math
from typing import Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from modlm.architectures.gpt2 import GPT2Backbone
from modlm.blocks.hnet import (
    CausalGRUStack,
    HNetStage,
    HNetState,
    Mamba2Stack,
)


class HNetForCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 256,
        block_size: int = 512,
        main_net: Optional[nn.Module] = None,
        n_layer: int = 6,
        n_head: int = 8,
        n_embd: int = 256,
        stage_dims: Sequence[int] = (128,),
        stage_ratios: Sequence[float] = (4.5,),
        outer_layers: int = 2,
        outer_mixer: str = "gru",
        encoder_fn: Optional[Callable[[int], nn.Module]] = None,
        decoder_fn: Optional[Callable[[int], nn.Module]] = None,
        dropout: float = 0.2,
        causal: bool = True,
        pos_emb: str = "rope",
        ratio_loss_weight: float = 0.03,
        tie_word_embeddings: bool = True,
        apply_main_norm: Optional[bool] = None,
    ):
        super().__init__()
        assert causal, "H-Net dynamic chunking is causal-only"
        assert vocab_size > 0 and block_size > 0
        assert len(stage_dims) == len(stage_ratios) and len(stage_dims) >= 1
        assert outer_mixer in ("gru", "mamba2"), (
            f"Unknown outer_mixer '{outer_mixer}', expected 'gru' or 'mamba2'"
        )

        self.block_size = block_size
        self.causal = causal
        self.ratio_loss_weight = ratio_loss_weight
        self.tie_word_embeddings = tie_word_embeddings

        if main_net is None:
            main_net = GPT2Backbone(
                block_size=block_size,
                n_layer=n_layer,
                n_head=n_head,
                n_embd=n_embd,
                dropout=dropout,
                causal=True,
                pos_emb=pos_emb,
                final_norm=False,
            )
            inner_dim = n_embd
            if apply_main_norm is None:
                apply_main_norm = True
        else:
            inner_dim = getattr(main_net, "d_model", getattr(main_net, "n_embd", None))
            assert inner_dim is not None, (
                "Injected main_net must expose a `d_model` or `n_embd` attribute"
            )
            if apply_main_norm is None:
                has_norm = isinstance(getattr(main_net, "ln_f", None), nn.Module) and not isinstance(
                    getattr(main_net, "ln_f", None), nn.Identity
                )
                apply_main_norm = not has_norm

        d_0 = stage_dims[0]
        self.wte = nn.Embedding(vocab_size, d_0)

        def _make_outer(dim: int, fn: Optional[Callable[[int], nn.Module]]) -> nn.Module:
            if fn is not None:
                return fn(dim)
            if outer_mixer == "mamba2":
                return Mamba2Stack(dim, n_layer=outer_layers, dropout=dropout)
            return CausalGRUStack(dim, n_layer=outer_layers, dropout=dropout)

        all_dims = list(stage_dims) + [inner_dim]
        current: nn.Module = main_net
        for s in reversed(range(len(stage_dims))):
            d_outer, d_inner = all_dims[s], all_dims[s + 1]
            enc = _make_outer(d_outer, encoder_fn)
            dec = _make_outer(d_outer, decoder_fn)
            stage_apply_norm = apply_main_norm if s == len(stage_dims) - 1 else True
            current = HNetStage(
                encoder=enc,
                main_net=current,
                decoder=dec,
                d_outer=d_outer,
                d_inner=d_inner,
                target_N=stage_ratios[s],
                apply_main_norm=stage_apply_norm,
            )

        self.hnet = current
        self.lm_head = nn.Linear(d_0, vocab_size, bias=False)

        self.apply(self._init_weights)

        if tie_word_embeddings:
            self.wte.weight = self.lm_head.weight

        total_residual_layers = max(
            getattr(main_net, "n_layer", n_layer) + 2 * len(stage_dims) * outer_layers,
            1,
        )
        residual_std = 0.02 / math.sqrt(2 * total_residual_layers)
        with torch.no_grad():
            for pn, p in self.named_parameters():
                if pn.endswith(("c_proj.weight", "o_proj.weight", "out_proj.weight")):
                    p.normal_(mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            if not getattr(module.weight, "_no_reinit", False):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None and not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            if not getattr(module.weight, "_no_reinit", False):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_param_groups(
        self,
        base_lr: float,
        weight_decay: float = 0.1,
        stage_lr_multipliers: Optional[Sequence[float]] = None,
    ) -> list[dict]:
        stages: list[HNetStage] = []
        node: nn.Module = self.hnet
        while isinstance(node, HNetStage):
            stages.append(node)
            node = node.main_net
        main_net = node

        num_buckets = len(stages) + 1
        if stage_lr_multipliers is None:
            multipliers = [1.0] * num_buckets
        else:
            assert len(stage_lr_multipliers) == num_buckets, (
                f"Expected {num_buckets} stage_lr_multipliers, got {len(stage_lr_multipliers)}"
            )
            multipliers = list(stage_lr_multipliers)

        seen: set[int] = set()
        groups: list[dict] = []

        def _add_module_params(mod: nn.Module, lr: float):
            decay_params = []
            no_decay_params = []
            for p in mod.parameters():
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                if p.ndim >= 2:
                    decay_params.append(p)
                else:
                    no_decay_params.append(p)
            if decay_params:
                groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay})
            if no_decay_params:
                groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0})

        # Outermost embeddings and head use stage 0 multiplier
        _add_module_params(self.wte, base_lr * multipliers[0])
        _add_module_params(self.lm_head, base_lr * multipliers[0])

        for s, stage in enumerate(stages):
            lr_s = base_lr * multipliers[s]
            for sub in (
                stage.encoder,
                stage.decoder,
                stage.enc_norm,
                stage.main_norm,
                stage.dec_norm,
                stage.chunker,
                stage.dechunker,
                stage.res_proj,
            ):
                _add_module_params(sub, lr_s)
            if stage.pad_vec is not None and stage.pad_vec.requires_grad and id(stage.pad_vec) not in seen:
                seen.add(id(stage.pad_vec))
                groups.append({"params": [stage.pad_vec], "lr": lr_s, "weight_decay": 0.0})

        _add_module_params(main_net, base_lr * multipliers[-1])
        return groups

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_kvs: Optional[HNetState] = None,
        use_cache: bool = False,
        return_last_only: bool = False,
    ):
        if not torch.compiler.is_compiling():
            B, T = idx.shape
            past_len = past_kvs.seq_len if past_kvs is not None else 0
            assert T > 0 and past_len + T <= self.block_size, (
                f"Sequence length {past_len + T} exceeds block_size {self.block_size}"
            )
            if targets is not None:
                assert not return_last_only, "return_last_only=True is incompatible with targets"

        x = self.wte(idx)
        valid_mask = attention_mask.bool() if attention_mask is not None else None

        if use_cache:
            hidden, ratio_loss, present_kvs = self.hnet(
                x, valid_mask=valid_mask, state=past_kvs, use_cache=True
            )
        else:
            hidden, ratio_loss = self.hnet(x, valid_mask=valid_mask)
            present_kvs = None

        if targets is not None:
            logits = self.lm_head(hidden)
            ar_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
            loss = ar_loss + self.ratio_loss_weight * ratio_loss
        elif return_last_only:
            logits = self.lm_head(hidden[:, [-1], :])
            loss = None
        else:
            logits = self.lm_head(hidden)
            loss = None

        if use_cache:
            return logits, loss, present_kvs
        return logits, loss


class ByteHNetGPT2(HNetForCausalLM):
    def __init__(
        self,
        vocab_size: int = 256,
        byte_block_size: int = 512,
        n_layer: int = 6,
        n_head: int = 8,
        n_embd: int = 256,
        stage_dims: Sequence[int] = (128,),
        stage_ratios: Sequence[float] = (4.5,),
        outer_layers: int = 2,
        dropout: float = 0.2,
        causal: bool = True,
        pos_emb: str = "rope",
        ratio_loss_weight: float = 0.03,
    ):
        super().__init__(
            vocab_size=vocab_size,
            block_size=byte_block_size,
            n_layer=n_layer,
            n_head=n_head,
            n_embd=n_embd,
            stage_dims=stage_dims,
            stage_ratios=stage_ratios,
            outer_layers=outer_layers,
            dropout=dropout,
            causal=causal,
            pos_emb=pos_emb,
            ratio_loss_weight=ratio_loss_weight,
        )
        self.byte_block_size = byte_block_size