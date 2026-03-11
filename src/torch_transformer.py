"""Native PyTorch transformer primitives used by generator/policy modules.

This module replaces the small subset of x-transformers APIs that the codebase
relies on: attention blocks, feed-forward blocks, rotary embedding helpers, and
the Intermediates cache container.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from torch import Tensor, nn


@dataclass
class Intermediates:
    """Cache/state container compatible with existing decoder code paths."""

    cached_key: Tensor | None = None
    cached_value: Tensor | None = None
    post_softmax_attn: Tensor | None = None


def _rotate_half(x: Tensor) -> Tensor:
    x_even = x[..., ::2]
    x_odd = x[..., 1::2]
    stacked = torch.stack((-x_odd, x_even), dim=-1)
    return stacked.flatten(-2)


def _apply_rotary(x: Tensor, rope: Tuple[Tensor, Tensor] | None) -> Tensor:
    if rope is None:
        return x
    if x.shape[-2] == 0:
        return x
    cos, sin = rope
    seq_len = x.shape[-2]
    if cos.shape[-2] != seq_len:
        if cos.shape[-2] > seq_len:
            cos = cos[..., -seq_len:, :]
            sin = sin[..., -seq_len:, :]
        else:
            raise ValueError(
                f"RoPE sequence length mismatch: tensor len={seq_len}, rope len={cos.shape[-2]}."
            )
    # Expected broadcastable shapes:
    # x   : (B, H, L, D)
    # cos : (B, 1, L, D_rope)
    # sin : (B, 1, L, D_rope)
    rot_dim = min(x.shape[-1], cos.shape[-1], sin.shape[-1])
    if rot_dim <= 0:
        return x
    x_rot = x[..., :rot_dim]
    cos = cos[..., :rot_dim].to(device=x.device, dtype=x.dtype)
    sin = sin[..., :rot_dim].to(device=x.device, dtype=x.dtype)
    x_rot = (x_rot * cos) + (_rotate_half(x_rot) * sin)
    if rot_dim == x.shape[-1]:
        return x_rot
    return torch.cat([x_rot, x[..., rot_dim:]], dim=-1)


def _expand_attn_mask(
    attn_mask: Tensor,
    *,
    batch_size: int,
    q_len: int,
    k_len: int,
) -> Tensor:
    """Normalize bool masks to (B, 1, Q, K) with True=allowed convention."""
    mask = attn_mask
    if mask.dtype != torch.bool:
        raise TypeError("Only boolean attention masks are supported in this path.")
    if mask.ndim == 2:
        # (Q, K)
        if mask.shape != (q_len, k_len):
            raise ValueError("attn_mask shape does not match query/key lengths.")
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 3:
        # (B, Q, K)
        if mask.shape[0] != batch_size or mask.shape[1] != q_len or mask.shape[2] != k_len:
            raise ValueError("attn_mask shape does not match batch/query/key lengths.")
        mask = mask.unsqueeze(1)
    elif mask.ndim == 4:
        # (B, 1|H, Q, K)
        if mask.shape[0] != batch_size or mask.shape[-2:] != (q_len, k_len):
            raise ValueError("attn_mask shape does not match batch/query/key lengths.")
    else:
        raise ValueError("attn_mask must have rank 2, 3, or 4.")
    return mask


class RotaryEmbedding(nn.Module):
    """Simple RoPE helper returning (cos, sin) pairs for precomputed positions."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim <= 0 or dim % 2 != 0:
            raise ValueError(f"RotaryEmbedding dim must be a positive even integer, got {dim}.")
        inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.dim = int(dim)

    def forward(self, positions: Tensor) -> tuple[Tensor, Tensor]:
        if positions.ndim == 1:
            positions = positions.unsqueeze(0)
        if positions.ndim != 2:
            raise ValueError(
                f"positions must have shape (B, L) or (L,), got {tuple(positions.shape)}."
            )
        pos = positions.to(dtype=self.inv_freq.dtype)
        freqs = pos.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)  # (B, L, D/2)
        freqs = torch.repeat_interleave(freqs, repeats=2, dim=-1)  # (B, L, D)
        cos = freqs.cos().unsqueeze(1)  # (B, 1, L, D)
        sin = freqs.sin().unsqueeze(1)  # (B, 1, L, D)
        return cos, sin


class FeedForward(nn.Module):
    """Transformer FFN block matching the x-transformers constructor shape."""

    def __init__(self, *, dim: int, mult: float = 4.0, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = max(1, int(round(float(dim) * float(mult))))
        self.ff = nn.Sequential(
            nn.Sequential(nn.Linear(dim, hidden), nn.GELU()),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.ff(x)


class Attention(nn.Module):
    """Multi-head attention with optional cache and RoPE support."""

    def __init__(
        self,
        *,
        dim: int,
        dim_head: int,
        heads: int,
        causal: bool = False,
        dropout: float = 0.0,
        flash: bool = False,
    ) -> None:
        super().__init__()
        if dim_head <= 0 or heads <= 0:
            raise ValueError("dim_head and heads must be positive integers.")
        inner_dim = int(dim_head) * int(heads)
        self.dim_head = int(dim_head)
        self.heads = int(heads)
        self.causal = bool(causal)
        self.scale = float(dim_head) ** -0.5

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_k = nn.Linear(dim, inner_dim, bias=False)
        self.to_v = nn.Linear(dim, inner_dim, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        self.attn_dropout = nn.Dropout(dropout)

    def _split_heads(self, x: Tensor) -> Tensor:
        bsz, seq_len, _ = x.shape
        x = x.view(bsz, seq_len, self.heads, self.dim_head)
        return x.permute(0, 2, 1, 3)  # (B, H, L, Dh)

    def _merge_heads(self, x: Tensor) -> Tensor:
        bsz, heads, seq_len, head_dim = x.shape
        x = x.permute(0, 2, 1, 3).contiguous()
        return x.view(bsz, seq_len, heads * head_dim)

    def forward(
        self,
        x: Tensor,
        *,
        context: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        attn_mask: Optional[Tensor] = None,
        return_intermediates: bool = False,
        cache: Optional[Intermediates] = None,
        rotary_pos_emb: Optional[tuple[Tensor, Tensor]] = None,
        context_rotary_pos_emb: Optional[tuple[Tensor, Tensor]] = None,
    ) -> Tensor | tuple[Tensor, Intermediates]:
        source = x if context is None else context
        bsz, q_len, _ = x.shape

        q = self._split_heads(self.to_q(x))
        k = self._split_heads(self.to_k(source))
        v = self._split_heads(self.to_v(source))

        if context is None:
            q = _apply_rotary(q, rotary_pos_emb)
            k = _apply_rotary(k, rotary_pos_emb)
        else:
            q = _apply_rotary(q, rotary_pos_emb)
            k = _apply_rotary(k, context_rotary_pos_emb)

        if cache is not None and cache.cached_key is not None and cache.cached_value is not None:
            k = torch.cat([cache.cached_key, k], dim=2)
            v = torch.cat([cache.cached_value, v], dim=2)
        k_len = k.shape[2]

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, Q, K)
        allow_mask: Tensor | None = None

        if attn_mask is not None:
            allow_mask = _expand_attn_mask(
                attn_mask.to(device=scores.device),
                batch_size=bsz,
                q_len=q_len,
                k_len=k_len,
            )

        key_mask = context_mask if context is not None else mask
        if key_mask is not None:
            if key_mask.ndim != 2 or key_mask.shape[0] != bsz or key_mask.shape[1] != k_len:
                raise ValueError("Attention key mask must have shape (B, K).")
            key_allow = key_mask.to(device=scores.device, dtype=torch.bool).view(bsz, 1, 1, k_len)
            allow_mask = key_allow if allow_mask is None else (allow_mask & key_allow)

        if self.causal and context is None:
            past_len = (
                int(cache.cached_key.shape[2])
                if cache is not None and cache.cached_key is not None
                else 0
            )
            q_positions = torch.arange(q_len, device=scores.device) + past_len
            k_positions = torch.arange(k_len, device=scores.device)
            causal_allow = k_positions.view(1, 1, 1, -1) <= q_positions.view(1, 1, -1, 1)
            allow_mask = causal_allow if allow_mask is None else (allow_mask & causal_allow)

        fully_blocked: Tensor | None = None
        if allow_mask is not None:
            scores = scores.masked_fill(~allow_mask, torch.finfo(scores.dtype).min)
            fully_blocked = ~allow_mask.any(dim=-1, keepdim=True)

        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
        if fully_blocked is not None:
            probs = torch.where(fully_blocked, torch.zeros_like(probs), probs)
        probs = self.attn_dropout(probs)

        out = torch.matmul(probs, v)
        out = self._merge_heads(out)
        out = self.to_out(out)

        if mask is not None:
            if mask.ndim == 2 and mask.shape == (bsz, q_len):
                out = torch.where(
                    mask.to(device=out.device, dtype=torch.bool).unsqueeze(-1),
                    out,
                    torch.zeros_like(out),
                )

        if not return_intermediates:
            return out

        inter = Intermediates(
            cached_key=k,
            cached_value=v,
            post_softmax_attn=probs,
        )
        return out, inter
