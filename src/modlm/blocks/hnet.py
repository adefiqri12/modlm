from dataclasses import dataclass
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from modlm.blocks.norm import RMSNorm

try:
    from mamba_ssm.modules.mamba2 import Mamba2
    _HAS_MAMBA2 = True
except ImportError:
    Mamba2 = None
    _HAS_MAMBA2 = False

try:
    from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    _HAS_MAMBA_CHUNK_SCAN = True
except ImportError:
    mamba_chunk_scan_combined = None
    _HAS_MAMBA_CHUNK_SCAN = False


@dataclass
class RoutingState:
    last_k: Optional[torch.Tensor] = None
    has_prev: Optional[torch.Tensor] = None


@dataclass
class DeChunkState:
    last_val: torch.Tensor


@dataclass
class HNetState:
    encoder_state: Any = None
    routing_state: Optional[RoutingState] = None
    main_state: Any = None
    main_chunk_mask: Optional[torch.Tensor] = None
    dechunk_state: Optional[DeChunkState] = None
    decoder_state: Any = None
    seq_len: int = 0


class CausalGRUStack(nn.Module):
    def __init__(self, d_model: int, n_layer: int = 2, dropout: float = 0.0):
        super().__init__()
        assert d_model > 0 and n_layer > 0
        self.d_model = d_model
        self.n_layer = n_layer
        self.supports_mask = False
        self.supports_cache = True
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layer)])
        self.grus = nn.ModuleList([
            nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
            for _ in range(n_layer)
        ])
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kvs: Optional[list] = None,
        use_cache: bool = False,
    ):
        # x: (B, L, d_model)
        present_kvs = [] if use_cache else None
        for i, (norm, gru) in enumerate(zip(self.norms, self.grus)):
            h_past = past_kvs[i] if past_kvs is not None else None
            h, h_next = gru(norm(x), h_past)
            x = x + self.drop(h)
            if use_cache:
                present_kvs.append(h_next.detach())
        return (x, present_kvs) if use_cache else x


class Mamba2Stack(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layer: int = 2,
        d_state: int = 128,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        dropout: float = 0.0,
    ):
        super().__init__()
        if not _HAS_MAMBA2:
            raise ImportError(
                "mamba_ssm is required for Mamba2Stack; install mamba-ssm or use CausalGRUStack"
            )
        assert d_model > 0 and n_layer > 0
        self.d_model = d_model
        self.n_layer = n_layer
        self.supports_mask = False
        self.supports_cache = False
        self.norms = nn.ModuleList([RMSNorm(d_model) for _ in range(n_layer)])
        self.blocks = nn.ModuleList([
            Mamba2(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                headdim=headdim,
                layer_idx=i,
            )
            for i in range(n_layer)
        ])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        # x: (B, L, d_model)
        for norm, block in zip(self.norms, self.blocks):
            x = x + self.drop(block(norm(x)))
        return x


class DynamicChunker(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.eye_(self.w_q.weight)
        nn.init.eye_(self.w_k.weight)
        self.w_q.weight._no_reinit = True
        self.w_k.weight._no_reinit = True

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        state: Optional[RoutingState] = None,
        use_cache: bool = False,
    ):
        # x: (B, L, D)
        B, L, _ = x.shape
        q = F.normalize(self.w_q(x), dim=-1)
        k = F.normalize(self.w_k(x), dim=-1)

        if state is not None and state.last_k is not None:
            k_prev = torch.cat([state.last_k, k[:, :-1]], dim=1)
            cos_sim = (q * k_prev).sum(dim=-1)
            p = 0.5 * (1.0 - cos_sim)
            if state.has_prev is not None:
                p_first = torch.where(state.has_prev, p[:, 0], torch.ones_like(p[:, 0]))
                p = torch.cat([p_first.unsqueeze(1), p[:, 1:]], dim=1)
        else:
            cos_sim = (q[:, 1:] * k[:, :-1]).sum(dim=-1)
            p_rest = 0.5 * (1.0 - cos_sim)
            p_first = torch.ones((B, 1), device=x.device, dtype=x.dtype)
            p = torch.cat([p_first, p_rest], dim=1)

        if valid_mask is not None:
            valid_bool = valid_mask.bool()
            if state is None or state.has_prev is None:
                first_valid = valid_bool & (valid_bool.cumsum(dim=1) == 1)
            else:
                # If a row had no previous valid token, its first valid token here starts a chunk
                first_valid = (
                    valid_bool
                    & (valid_bool.cumsum(dim=1) == 1)
                    & (~state.has_prev.unsqueeze(1))
                )
            p = torch.where(first_valid, torch.ones_like(p), p)
            p = p * valid_bool.to(x.dtype)

        b = (p >= 0.5).to(x.dtype)

        if not use_cache:
            return p, b

        if valid_mask is not None:
            valid_bool = valid_mask.bool()
            has_valid_here = valid_bool.any(dim=1)
            last_valid_idx = (valid_bool.long() * torch.arange(L, device=x.device)).argmax(dim=1)
            k_last = k[torch.arange(B, device=x.device), last_valid_idx].unsqueeze(1)
            if state is not None and state.last_k is not None:
                last_k = torch.where(has_valid_here.view(B, 1, 1), k_last, state.last_k)
                has_prev = state.has_prev | has_valid_here
            else:
                last_k = k_last
                has_prev = has_valid_here
        else:
            last_k = k[:, -1:, :]
            has_prev = torch.ones((B,), device=x.device, dtype=torch.bool)

        next_state = RoutingState(last_k=last_k.detach(), has_prev=has_prev.detach())
        return p, b, next_state


class ChunkLayer(nn.Module):
    def forward(self, x: torch.Tensor, p: torch.Tensor, b: torch.Tensor):
        # x: (B, L, D), p: (B, L), b: (B, L)
        B, _, D = x.shape
        b_bool = b > 0.5
        num_chunks = b_bool.sum(dim=1)
        max_M = int(num_chunks.max().item())

        if max_M == 0:
            x_chunks = x.new_zeros((B, 0, D))
            p_chunks = p.new_zeros((B, 0))
            chunk_mask = torch.zeros((B, 0), device=x.device, dtype=torch.bool)
            return x_chunks, p_chunks, chunk_mask

        sorted_idx = torch.argsort((~b_bool).to(torch.int64), dim=1, stable=True)
        gather_idx = sorted_idx[:, :max_M]

        x_chunks = torch.gather(x, dim=1, index=gather_idx.unsqueeze(-1).expand(-1, -1, D))
        p_chunks = torch.gather(p, dim=1, index=gather_idx)
        chunk_mask = torch.arange(max_M, device=x.device).unsqueeze(0) < num_chunks.unsqueeze(1)

        x_chunks = x_chunks * chunk_mask.unsqueeze(-1).to(x.dtype)
        p_chunks = p_chunks * chunk_mask.to(p.dtype)
        return x_chunks, p_chunks, chunk_mask


def downsample_padded(x: torch.Tensor, p: torch.Tensor, b: torch.Tensor):
    return ChunkLayer()(x, p, b)


class DynamicDechunker(nn.Module):
    @staticmethod
    def _scan_mamba(
        z_hat_f: torch.Tensor,
        p_chunks_f: torch.Tensor,
        prev: torch.Tensor,
        chunk_mask: Optional[torch.Tensor],
        has_state: bool,
        use_cache: bool,
    ):
        B, M, D = z_hat_f.shape
        p_eff = (
            torch.where(chunk_mask, p_chunks_f, 0.0)
            if chunk_mask is not None
            else p_chunks_f
        )
        dt = (
            torch.where(chunk_mask, -torch.log1p(-p_chunks_f), 0.0)
            if chunk_mask is not None
            else -torch.log1p(-p_chunks_f)
        )
        B_coeff = torch.where(
            p_eff > 0.0, p_eff / dt.clamp(min=1e-12), 1.0
        ).view(B, M, 1, 1)
        C_coeff = z_hat_f.new_ones((B, M, 1, 1))
        A_coeff = z_hat_f.new_full((1,), -1.0)
        init_states = prev.view(B, 1, D, 1) if has_state else None
        scan_res = mamba_chunk_scan_combined(
            z_hat_f.unsqueeze(2),
            dt.unsqueeze(-1),
            A_coeff,
            B_coeff,
            C_coeff,
            chunk_size=256,
            initial_states=init_states,
            dt_softplus=False,
            return_final_states=use_cache,
        )
        if use_cache:
            scan_out, final_states = scan_res
            prev = final_states.view(B, D)
        else:
            scan_out = scan_res
        return scan_out.squeeze(2), prev

    def forward(
        self,
        z_hat: torch.Tensor,
        p_chunks: torch.Tensor,
        p_orig: torch.Tensor,
        b_orig: torch.Tensor,
        chunk_mask: Optional[torch.Tensor] = None,
        state: Optional[DeChunkState] = None,
        use_cache: bool = False,
    ):
        # z_hat: (B, M, D), p_chunks: (B, M), p_orig: (B, L), b_orig: (B, L)
        B, M, D = z_hat.shape
        L = p_orig.size(1)

        prev = (
            state.last_val.float()
            if state is not None
            else z_hat.new_zeros((B, D), dtype=torch.float32)
        )

        if M == 0:
            z_tilde = prev.unsqueeze(1).expand(B, L, D)
            next_state = DeChunkState(last_val=prev.detach()) if use_cache else None
        else:
            z_hat_f = z_hat.float()
            p_chunks_f = p_chunks.float().clamp(1e-4, 1.0 - 1e-4)

            if z_hat.is_cuda and _HAS_MAMBA_CHUNK_SCAN:
                z_bar, prev = self._scan_mamba(
                    z_hat_f,
                    p_chunks_f,
                    prev,
                    chunk_mask,
                    has_state=state is not None,
                    use_cache=use_cache,
                )
            else:
                z_bar_steps = []
                for m in range(M):
                    pm = p_chunks_f[:, m : m + 1]
                    updated = pm * z_hat_f[:, m] + (1.0 - pm) * prev
                    if chunk_mask is not None:
                        prev = torch.where(chunk_mask[:, m : m + 1], updated, prev)
                    else:
                        prev = updated
                    z_bar_steps.append(prev)
                z_bar = torch.stack(z_bar_steps, dim=1)  # (B, M, D)

            cumsum_b = b_orig.cumsum(dim=1).long()
            has_chunk = cumsum_b > 0
            chunk_idx = (cumsum_b - 1).clamp(min=0, max=M - 1)
            z_tilde = torch.gather(
                z_bar, dim=1, index=chunk_idx.unsqueeze(-1).expand(-1, -1, D)
            )
            if state is not None:
                z_tilde = torch.where(
                    has_chunk.unsqueeze(-1), z_tilde, state.last_val.float().unsqueeze(1)
                )
            else:
                z_tilde = z_tilde * has_chunk.unsqueeze(-1).float()

            next_state = DeChunkState(last_val=prev.detach()) if use_cache else None

        p_orig_f = p_orig.float()
        c = torch.where(b_orig > 0.5, p_orig_f, 1.0 - p_orig_f)
        ste_c = c + (1.0 - c).detach()
        out = ste_c.unsqueeze(-1) * z_tilde

        if use_cache:
            return out, next_state
        return out


def compute_ratio_loss(
    p: torch.Tensor,
    b: torch.Tensor,
    target_N: float,
    valid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    assert target_N > 1.0, f"target_N must be > 1.0, got {target_N}"
    b_f = b.float()
    p_f = p.float()
    if valid_mask is not None:
        m_f = valid_mask.float()
        denom = m_f.sum().clamp(min=1.0)
        F_val = (b_f * m_f).sum() / denom
        G_val = (p_f * m_f).sum() / denom
    else:
        F_val = b_f.mean()
        G_val = p_f.mean()

    return (target_N / (target_N - 1.0)) * (
        (target_N - 1.0) * F_val * G_val + (1.0 - F_val) * (1.0 - G_val)
    )


class HNetStage(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        main_net: nn.Module,
        decoder: nn.Module,
        d_outer: int,
        d_inner: int,
        target_N: float = 4.5,
        apply_main_norm: bool = True,
    ):
        super().__init__()
        assert d_inner >= d_outer, "H-Net requires monotone dimensions (d_inner >= d_outer)"
        self.encoder = encoder
        self.main_net = main_net
        self.decoder = decoder
        self.d_outer = d_outer
        self.d_inner = d_inner
        self.target_N = target_N
        self.supports_mask = True
        self.supports_cache = True

        self.enc_norm = RMSNorm(d_outer)
        self.main_norm = RMSNorm(d_inner) if apply_main_norm else nn.Identity()
        self.dec_norm = RMSNorm(d_outer)

        self.chunker = DynamicChunker(d_outer)
        self.chunk_layer = ChunkLayer()
        self.dechunker = DynamicDechunker()

        self.res_proj = nn.Linear(d_outer, d_outer, bias=False)
        nn.init.zeros_(self.res_proj.weight)
        self.res_proj.weight._no_reinit = True

        if d_inner > d_outer:
            self.pad_vec = nn.Parameter(torch.zeros(d_inner - d_outer))
            self.pad_vec._no_reinit = True
        else:
            self.pad_vec = None

    def _expand_dim(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad_vec is None:
            return x
        pad = self.pad_vec.view(1, 1, -1).expand(x.size(0), x.size(1), -1)
        return torch.cat([x, pad], dim=-1)

    def _call_mixer(
        self,
        module: nn.Module,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        state: Any = None,
        use_cache: bool = False,
    ):
        if isinstance(module, HNetStage):
            return module(x, valid_mask=mask, state=state, use_cache=use_cache)

        kwargs = {}
        if mask is not None and getattr(module, "supports_mask", False):
            kwargs["attention_mask"] = mask
        if use_cache:
            assert getattr(module, "supports_cache", False), (
                f"{type(module).__name__} does not support use_cache=True"
            )
            kwargs["past_kvs"] = state
            kwargs["use_cache"] = True

        return module(x, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
        state: Optional[HNetState] = None,
        use_cache: bool = False,
    ):
        # x: (B, L, d_outer)
        B, L, _ = x.shape

        if use_cache:
            enc_out, next_enc_state = self._call_mixer(
                self.encoder,
                x,
                mask=valid_mask,
                state=state.encoder_state if state is not None else None,
                use_cache=True,
            )
        else:
            enc_out = self._call_mixer(self.encoder, x, mask=valid_mask)
            next_enc_state = None
        x_hat = self.enc_norm(enc_out)

        if use_cache:
            p, b, next_routing_state = self.chunker(
                x_hat,
                valid_mask=valid_mask,
                state=state.routing_state if state is not None else None,
                use_cache=True,
            )
        else:
            p, b = self.chunker(x_hat, valid_mask=valid_mask)
            next_routing_state = None

        r_loss = compute_ratio_loss(p, b, self.target_N, valid_mask=valid_mask)
        x_chunks, p_chunks, chunk_mask = self.chunk_layer(x_hat, p, b)
        M = x_chunks.size(1)

        if M == 0:
            z_hat = x_hat.new_zeros((B, 0, self.d_outer))
            next_main_state = state.main_state if state is not None else None
            next_main_chunk_mask = state.main_chunk_mask if state is not None else None
        else:
            x_inner = self._expand_dim(x_chunks)
            if isinstance(self.main_net, HNetStage):
                main_mask = chunk_mask
                next_main_chunk_mask = None
            else:
                if use_cache and state is not None and state.main_chunk_mask is not None:
                    full_chunk_mask = torch.cat([state.main_chunk_mask, chunk_mask], dim=1)
                else:
                    full_chunk_mask = chunk_mask
                main_mask = full_chunk_mask
                next_main_chunk_mask = full_chunk_mask.detach() if use_cache else None

            if isinstance(self.main_net, HNetStage):
                if use_cache:
                    z_inner, inner_r_loss, next_main_state = self._call_mixer(
                        self.main_net,
                        x_inner,
                        mask=main_mask,
                        state=state.main_state if state is not None else None,
                        use_cache=True,
                    )
                else:
                    z_inner, inner_r_loss = self._call_mixer(
                        self.main_net, x_inner, mask=main_mask
                    )
                    next_main_state = None
                r_loss = r_loss + inner_r_loss
            else:
                if use_cache:
                    z_inner, next_main_state = self._call_mixer(
                        self.main_net,
                        x_inner,
                        mask=main_mask,
                        state=state.main_state if state is not None else None,
                        use_cache=True,
                    )
                else:
                    z_inner = self._call_mixer(self.main_net, x_inner, mask=main_mask)
                    next_main_state = None

            z_inner = self.main_norm(z_inner)
            z_hat = z_inner[..., : self.d_outer]

        if use_cache:
            z_dechunk, next_dechunk_state = self.dechunker(
                z_hat,
                p_chunks,
                p,
                b,
                chunk_mask=chunk_mask,
                state=state.dechunk_state if state is not None else None,
                use_cache=True,
            )
        else:
            z_dechunk = self.dechunker(
                z_hat,
                p_chunks,
                p,
                b,
                chunk_mask=chunk_mask,
            )
            next_dechunk_state = None

        z = (z_dechunk.float() + self.res_proj(x_hat).float()).to(x_hat.dtype)

        if use_cache:
            dec_out, next_dec_state = self._call_mixer(
                self.decoder,
                z,
                mask=valid_mask,
                state=state.decoder_state if state is not None else None,
                use_cache=True,
            )
        else:
            dec_out = self._call_mixer(self.decoder, z, mask=valid_mask)
            next_dec_state = None

        out = self.dec_norm(dec_out)

        if not use_cache:
            return out, r_loss

        prev_len = state.seq_len if state is not None else 0
        next_state = HNetState(
            encoder_state=next_enc_state,
            routing_state=next_routing_state,
            main_state=next_main_state,
            main_chunk_mask=next_main_chunk_mask,
            dechunk_state=next_dechunk_state,
            decoder_state=next_dec_state,
            seq_len=prev_len + L,
        )
        return out, r_loss, next_state

