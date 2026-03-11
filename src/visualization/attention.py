from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import torch
from src.torch_transformer import Intermediates


def average_attention_maps(
    attn_layers: list[Intermediates] | None,
    query_positions: torch.Tensor | Sequence[int] | None = None,
) -> torch.Tensor | None:
    """
    Average attention maps across layers and heads and optionally select a query slot.
    Returns a tensor of shape (B, query_len, key_len) or (B, key_len) when the query
    dimension has been squeezed/selected.
    """
    if not attn_layers:
        return None

    valid_maps = []
    for layer in attn_layers:
        if layer is None:
            continue
        attn = getattr(layer, "post_softmax_attn", None)
        if attn is None:
            continue
        valid_maps.append(attn)
    if not valid_maps:
        return None

    stacked = torch.stack(valid_maps, dim=0)  # (num_layers, B, heads, q, k)
    averaged = stacked.mean(dim=0).mean(dim=1)  # (B, q, k)

    if averaged.ndim == 2:
        return averaged

    if query_positions is not None:
        query_tensor = torch.as_tensor(query_positions, dtype=torch.long, device=averaged.device)
        if query_tensor.ndim == 0:
            query_tensor = query_tensor.unsqueeze(0)
        clamped = query_tensor.clamp(min=0, max=max(averaged.size(1) - 1, 0))
        gather_idx = clamped.view(-1, 1, 1).expand(-1, 1, averaged.size(2))
        averaged = averaged.gather(1, gather_idx).squeeze(1)
    elif averaged.size(1) == 1:
        averaged = averaged[:, 0, :]
    else:
        averaged = averaged.mean(dim=1)
    return averaged


def build_attention_heatmaps(
    attn_layers: list[Intermediates] | None,
    history_indices: torch.Tensor,
    *,
    grid_side: int,
    n_cond_tokens: int = 0,
    query_positions: torch.Tensor | Sequence[int] | None = None,
) -> list[torch.Tensor]:
    """
    Convert averaged attention scores into spatial heatmaps aligned with the patch grid.
    """
    attn_scores = average_attention_maps(attn_layers, query_positions=query_positions)
    if attn_scores is None:
        return []

    if attn_scores.ndim == 1:
        attn_scores = attn_scores.unsqueeze(0)
    attn_scores = attn_scores.detach().cpu()
    if n_cond_tokens:
        attn_scores = attn_scores[:, n_cond_tokens:]

    history_cpu = history_indices.detach().cpu()
    if history_cpu.ndim == 1:
        history_cpu = history_cpu.unsqueeze(0)

    total_patches = grid_side * grid_side
    heatmaps: list[torch.Tensor] = []
    batch = min(attn_scores.size(0), history_cpu.size(0))

    for idx in range(batch):
        ctx_idx = history_cpu[idx]
        if ctx_idx.ndim == 0:
            ctx_idx = ctx_idx.unsqueeze(0)
        valid_mask = ctx_idx >= 0
        ctx_idx = ctx_idx[valid_mask]
        seq_len = int(ctx_idx.numel())
        if seq_len == 0:
            heatmaps.append(torch.zeros(grid_side, grid_side))
            continue
        weights = attn_scores[idx, :seq_len]
        flattened = torch.zeros(total_patches, dtype=weights.dtype)
        flattened[ctx_idx.long()] = weights
        heatmaps.append(flattened.view(grid_side, grid_side))
    return heatmaps


def save_attention_heatmap(
    heatmap: torch.Tensor,
    path: Path,
    title: str,
    *,
    grid_side: int | None = None,
    query_idx: int | None = None,
) -> None:
    """
    Persist a single attention heatmap to disk, optionally highlighting the query index.
    """
    array = heatmap.detach().cpu().float().numpy()
    vmax = float(array.max())
    if vmax <= 1e-6:
        vmax = 1.0
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(array, cmap="magma", vmin=0.0, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=10)
    if query_idx is not None and grid_side:
        row = query_idx // grid_side
        col = query_idx % grid_side
        marker = Rectangle(
            (col - 0.5, row - 0.5),
            1.0,
            1.0,
            linewidth=2.0,
            edgecolor="red",
            facecolor="none",
        )
        ax.add_patch(marker)
        ax.scatter([col], [row], marker="x", s=120, c="red", linewidths=2.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
