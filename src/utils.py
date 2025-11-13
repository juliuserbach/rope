import math
import torch
from contextlib import nullcontext
from typing import Any, Callable, Optional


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
        scale = getattr(vae, "scale_factor", None)
        if scale is None:
            scale = getattr(vae, "scaling_factor", None)
        if scale is None:
            scale = 0.2325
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
    given_patches,
    img_size: int,
    patch_size: int,
    *,
    return_cell_mask: bool = False,
):
    target_device = permuation.device
    if device != target_device:
        device = target_device

    tokens_batch, num_patches, dim_patch = patch_tokens.size()
    perm_batch = permuation.size(0)

    if perm_batch > tokens_batch:
        raise ValueError(
            f"Permutation batch size ({perm_batch}) cannot exceed patch token batch size ({tokens_batch})."
        )
    if perm_batch < tokens_batch:
        # Align patch tokens with the number of permutations we will process.
        patch_tokens = patch_tokens[:perm_batch]
        tokens_batch = perm_batch

    if patch_tokens.device != device:
        patch_tokens = patch_tokens.to(device)

    batch_size = tokens_batch
    if permuation.size(1) != num_patches:
        raise ValueError(
            f"Permutation length ({permuation.size(1)}) does not match number of patches ({num_patches})."
        )
    generated_patches = torch.zeros(
        batch_size, num_patches, dim_patch, device=device, dtype=patch_tokens.dtype
    )

    grid_side = img_size // patch_size
    expected_patches = grid_side * grid_side
    if num_patches != expected_patches:
        raise ValueError(
            f"Number of patches ({num_patches}) does not form a square grid of side {grid_side}."
        )
    sudoku_side = 9
    if grid_side % sudoku_side != 0:
        raise ValueError("Patch grid resolution must be divisible by the Sudoku grid.")
    patches_per_cell_side = grid_side // sudoku_side
    patches_per_cell = patches_per_cell_side * patches_per_cell_side
    given_cells = max(0, min(int(given_patches), sudoku_side * sudoku_side))
    num_prefill = min(given_cells * patches_per_cell, num_patches)

    given_cell_mask = None
    if return_cell_mask:
        given_cell_mask = torch.zeros(
            batch_size, sudoku_side * sudoku_side, dtype=torch.bool, device=device
        )

    if num_prefill > 0:
        cell_patch_indices = torch.empty(
            sudoku_side * sudoku_side,
            patches_per_cell,
            dtype=torch.long,
            device=device,
        )
        idx = 0
        for row in range(sudoku_side):
            row_start = row * patches_per_cell_side
            for col in range(sudoku_side):
                col_start = col * patches_per_cell_side
                patch_rows = torch.arange(
                    row_start, row_start + patches_per_cell_side, device=device
                ).unsqueeze(1)
                patch_cols = torch.arange(
                    col_start, col_start + patches_per_cell_side, device=device
                ).unsqueeze(0)
                cell_patch_indices[idx] = (patch_rows * grid_side + patch_cols).reshape(-1)
                idx += 1

        for b in range(batch_size):
            base_perm = permuation[b].clone()
            chosen_cells = torch.randperm(cell_patch_indices.size(0), device=device)[:given_cells]
            if return_cell_mask and chosen_cells.numel() > 0:
                given_cell_mask[b, chosen_cells] = True
            prefill_indices = cell_patch_indices[chosen_cells].reshape(-1)
            shuffle_order = torch.randperm(prefill_indices.numel(), device=device)
            prefill_indices = prefill_indices[shuffle_order]
            keep_mask = torch.ones(num_patches, dtype=torch.bool, device=device)
            keep_mask[prefill_indices] = False
            remaining = base_perm[keep_mask[base_perm]]
            permuation[b, :num_prefill] = prefill_indices
            permuation[b, num_prefill:] = remaining

        batch_idx = torch.arange(batch_size, device=device).unsqueeze(1)
        prefill_idx = permuation[:, :num_prefill]
        generated_patches[:, :num_prefill, :] = patch_tokens[batch_idx, prefill_idx, :]
    if return_cell_mask:
        mask = given_cell_mask.view(batch_size, sudoku_side, sudoku_side) if given_cell_mask is not None else None
        return generated_patches, permuation, num_prefill, mask
    return generated_patches, permuation, num_prefill
