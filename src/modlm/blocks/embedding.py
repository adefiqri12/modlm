import torch
import torch.nn as nn


def _is_compiling():
    if hasattr(torch, "compiler") and hasattr(torch.compiler, "is_compiling"):
        return torch.compiler.is_compiling()
    if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "is_compiling"):
        return torch._dynamo.is_compiling()
    return False


def apply_rope(x, cos, sin):
    orig_dtype = x.dtype
    x = x.float()
    cos = cos.float()
    sin = sin.float()
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    out = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    return out.to(orig_dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim, block_size, base=10000.0):
        super().__init__()
        assert head_dim > 0 and head_dim % 2 == 0, "head_dim must be positive and even"
        assert block_size > 0, "block_size must be positive"
        self.head_dim = head_dim
        self.block_size = block_size

        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(block_size, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (block_size, head_dim // 2)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Keep cached trig tables in float32 after .to(bfloat16/float16) so rotation
        # stays precise; apply_rope casts q/k to float32 and back anyway.
        if self.cos_cached.dtype in (torch.float16, torch.bfloat16):
            self.cos_cached = self.cos_cached.float()
            self.sin_cached = self.sin_cached.float()
        return self

    def forward(self, seq_len, position_ids=None, past_len=0):
        if not _is_compiling():
            assert seq_len > 0, "Input sequence length must be > 0"
            assert past_len + seq_len <= self.block_size, (
                f"Sequence length {past_len + seq_len} exceeds block_size {self.block_size}"
            )

        if position_ids is not None:
            if not _is_compiling():
                assert position_ids.numel() > 0, "position_ids must not be empty"
                assert position_ids.min() >= 0 and position_ids.max() < self.block_size, (
                    f"position_ids must be in [0, {self.block_size - 1}], "
                    f"got [{position_ids.min().item()}, {position_ids.max().item()}]"
                )
            # position_ids: (B, T) -> cos/sin: (B, 1, T, head_dim // 2)
            cos = self.cos_cached[position_ids].unsqueeze(1)
            sin = self.sin_cached[position_ids].unsqueeze(1)
            return cos, sin

        # (1, 1, T, head_dim // 2) broadcasts over batch B and n_heads
        cos = self.cos_cached[past_len : past_len + seq_len].unsqueeze(0).unsqueeze(0)
        sin = self.sin_cached[past_len : past_len + seq_len].unsqueeze(0).unsqueeze(0)
        return cos, sin


class LearnedPositionalEmbedding(nn.Embedding):
    def __init__(self, block_size, n_embd):
        assert block_size > 0, "block_size must be positive"
        super().__init__(block_size, n_embd)

    def forward(self, seq_len, position_ids=None, past_len=0):
        if not _is_compiling():
            assert seq_len > 0, "Input sequence length must be > 0"
            assert past_len + seq_len <= self.num_embeddings, (
                f"Sequence length {past_len + seq_len} exceeds block_size {self.num_embeddings}"
            )

        if position_ids is not None:
            return super().forward(position_ids)  # (B, T, n_embd)

        # 1D position lookup (T, n_embd) broadcasts over batch B without allocating (B, T) indices
        pos = torch.arange(past_len, past_len + seq_len, dtype=torch.long, device=self.weight.device)
        return super().forward(pos)

