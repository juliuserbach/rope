import math
import warnings
import torch
from contextlib import nullcontext
from typing import Any, Callable, Optional


def get_vae_scale_factor(vae: Any, *, default: float = 0.2325, warn_on_default: bool = True) -> float:
    """Resolve latent scale from either `scale_factor` or `scaling_factor`."""
    scale = getattr(vae, "scale_factor", None)
    if scale is None:
        scale = getattr(vae, "scaling_factor", None)
    if scale is None:
        if warn_on_default:
            warnings.warn(
                f"VAE has no scale_factor or scaling_factor attribute. "
                f"Using default scale factor {default}. "
                "Consider setting vae.scale_factor explicitly.",
                UserWarning,
                stacklevel=2,
            )
        return float(default)
    return float(scale)


def decode(vae, latent: torch.Tensor, *, output_range: str = "normalized") -> torch.Tensor:
    """
    Decode VAE latents back to images.

    Args:
        latent: Tensor of shape (B, C, H, W) or (B, H, W, C) with channels equal to the VAE embed_dim.
        output_range: "normalized" for [-1, 1], "unit" for [0, 1].
    Returns:
        Decoded images as (B, C, H, W) in the requested range.
    """
    if vae is None:
        raise RuntimeError("VAE is not attached; cannot decode latents.")
    if latent.ndim != 4:
        raise ValueError(f"Expected 4D latent tensor, got shape {latent.shape}.")

    z = latent
    # accept either channels-first or channels-last layout
    # if latent.shape[1] == vae.embed_dim:
    #     z = latent
    # elif latent.shape[-1] == vae.embed_dim:
    #     z = latent.permute(0, 3, 1, 2).contiguous()
    # else:
    #     raise ValueError(
    #         f"Latent tensor channel dimension ({latent.shape[1]} or {latent.shape[-1]}) "
    #         f"does not match VAE embed_dim ({vae.embed_dim})."
    #     )

    target_device = latent.device
    vae_device = next(vae.parameters()).device
    if z.device != vae_device:
        z = z.to(vae_device)

    with torch.no_grad():
        # iterate through slices of the batch if necessary to fit in memory
        max_batch_size = 64  # adjust based on memory constraints
        scale = get_vae_scale_factor(vae, warn_on_default=False)  # warning already emitted during encoding
        z = z / scale
        if z.shape[0] <= max_batch_size:
            decoded = vae.decode(z)
        else:
            decoded_slices = []
            for i in range(0, z.shape[0], max_batch_size):
                z_slice = z[i:i + max_batch_size]
                decoded_slice = vae.decode(z_slice)
                decoded_slices.append(decoded_slice)
            decoded = torch.cat(decoded_slices, dim=0)

    if decoded.device != target_device:
        decoded = decoded.to(target_device)

    if output_range == "normalized":
        return decoded
    if output_range == "unit":
        return torch.clamp((decoded + 1.0) * 0.5, 0.0, 1.0)
    raise ValueError(f"Unsupported output_range '{output_range}'. Expected 'normalized' or 'unit'.")


def fill_sudoku_patches(
    patch_tokens: torch.Tensor,
    permuation: torch.Tensor,
    device: torch.device,
    given_patches: torch.Tensor | int,
    img_size: int,
    patch_size: int,
    *,
    return_cell_mask: bool = False,
):
    # Align devices and shapes
    device = permuation.device
    if patch_tokens.device != device:
        patch_tokens = patch_tokens.to(device)

    batch_size, num_patches, dim_patch = patch_tokens.size()
    if permuation.size(0) != batch_size or permuation.size(1) != num_patches:
        raise ValueError("Permutation must match patch_tokens shape.")

    grid_side = img_size // patch_size
    if grid_side * grid_side != num_patches:
        raise ValueError("Number of patches must form a square grid.")
    if grid_side != 9:
        raise ValueError("Expected exactly one patch per Sudoku cell (grid size 9x9).")

    # given_patches directly equals given_cells (one patch per cell)
    if isinstance(given_patches, int):
        given_cells = torch.full(
            (batch_size,),
            max(0, min(given_patches, num_patches)),
            device=device,
            dtype=torch.long,
        )
    else:
        given_tensor = torch.as_tensor(given_patches, device=device)
        if given_tensor.ndim == 0:
            given_tensor = given_tensor.expand(batch_size)
        elif given_tensor.shape[0] != batch_size:
            raise ValueError(
                f"given_patches batch dimension ({given_tensor.shape[0]}) must match batch size ({batch_size})."
            )
        given_cells = torch.clamp(given_tensor.to(dtype=torch.long), 0, num_patches)

    num_prefill = given_cells
    max_prefill = int(num_prefill.max().item())

    generated_patches = torch.zeros(
        batch_size, num_patches, dim_patch, device=device, dtype=patch_tokens.dtype
    )
    given_cell_mask = (
        torch.zeros(batch_size, num_patches, dtype=torch.bool, device=device)
        if return_cell_mask
        else None
    )

    if max_prefill > 0:
        # take the first k entries of each permutation as givens
        prefill_indices = permuation[:, :max_prefill]  # (B, K)
        gathered = torch.gather(
            patch_tokens,
            dim=1,
            index=prefill_indices.unsqueeze(-1).expand(-1, -1, dim_patch),
        )
        valid_mask = torch.arange(max_prefill, device=device).unsqueeze(0) < num_prefill.unsqueeze(1)
        generated_patches[:, :max_prefill] = gathered * valid_mask.unsqueeze(-1)
        if given_cell_mask is not None:
            given_cell_mask.scatter_(1, prefill_indices, valid_mask)

    if return_cell_mask:
        return generated_patches, permuation, num_prefill, given_cell_mask.view(batch_size, 9, 9)
    return generated_patches, permuation, num_prefill


def prefill_sudoku_history(
    patch_tokens: torch.Tensor,
    num_given: torch.Tensor | int,
    *,
    img_size: int,
    patch_size: int,
    device: torch.device,
    permutation: torch.Tensor | None = None,
    require_uniform: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build prefilled history/masks using the same Sudoku prefill logic as eval.

    Returns:
        history: (B, K, dim_patch) prefilled patches (K = max num_given).
        history_idx: (B, K) indices of those patches; padded with -1 when needed.
        history_mask: (B, K) bool mask for valid prefilled entries.
        mask: (B, N) candidate mask with givens marked unavailable.
    """
    batch_size, num_patches, dim_patch = patch_tokens.size()
    if permutation is None:
        permutation = torch.argsort(
            torch.rand(batch_size, num_patches, device=device), dim=-1
        )
    else:
        if permutation.shape != (batch_size, num_patches):
            raise ValueError(
                f"permutation must have shape {(batch_size, num_patches)}, got {tuple(permutation.shape)}."
            )
        if permutation.device != device:
            permutation = permutation.to(device)
        if permutation.dtype != torch.long:
            permutation = permutation.long()
    prefilled, permutation, prefill_counts = fill_sudoku_patches(
        patch_tokens=patch_tokens,
        permuation=permutation,
        device=device,
        given_patches=num_given,
        img_size=img_size,
        patch_size=patch_size,
    )
    if require_uniform and prefill_counts.numel():
        if not torch.all(prefill_counts == prefill_counts[0]):
            raise ValueError("Prefill counts must be uniform across the batch.")

    max_prefill = int(prefill_counts.max().item()) if prefill_counts.numel() else 0
    if max_prefill <= 0:
        history = patch_tokens.new_empty(batch_size, 0, dim_patch)
        history_idx = patch_tokens.new_empty(batch_size, 0, dtype=torch.long)
        history_mask = patch_tokens.new_empty(batch_size, 0, dtype=torch.bool)
        mask = torch.ones(batch_size, num_patches, device=device, dtype=torch.bool)
        return history, history_idx, history_mask, mask

    valid_mask = (
        torch.arange(max_prefill, device=device).unsqueeze(0)
        < prefill_counts.unsqueeze(1)
    )
    history = prefilled[:, :max_prefill, :]
    history_idx = permutation[:, :max_prefill].masked_fill(~valid_mask, -1)
    history_mask = valid_mask

    mask = torch.ones(batch_size, num_patches, device=device, dtype=torch.bool)
    if valid_mask.any():
        batch_idx, step_idx = valid_mask.nonzero(as_tuple=True)
        mask[batch_idx, history_idx[batch_idx, step_idx]] = False

    return history, history_idx, history_mask, mask
