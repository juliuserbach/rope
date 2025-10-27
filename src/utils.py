import torch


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

    # accept either channels-first or channels-last layout
    if latent.shape[1] == vae.embed_dim:
        z = latent
    elif latent.shape[-1] == vae.embed_dim:
        z = latent.permute(0, 3, 1, 2).contiguous()
    else:
        raise ValueError(
            f"Latent tensor channel dimension ({latent.shape[1]} or {latent.shape[-1]}) "
            f"does not match VAE embed_dim ({vae.embed_dim})."
        )

    target_device = latent.device
    vae_device = next(vae.parameters()).device
    if z.device != vae_device:
        z = z.to(vae_device)

    with torch.no_grad():
        # iterate through slices of the batch if necessary to fit in memory
        max_batch_size = 64  # adjust based on memory constraints
        if z.shape[0] <= max_batch_size:
            decoded = vae.decode(z / 0.2325)
        else:
            decoded_slices = []
            for i in range(0, z.shape[0], max_batch_size):
                z_slice = z[i:i + max_batch_size]
                decoded_slice = vae.decode(z_slice / 0.2325)
                decoded_slices.append(decoded_slice)
            decoded = torch.cat(decoded_slices, dim=0)

    if decoded.device != target_device:
        decoded = decoded.to(target_device)

    if output_range == "normalized":
        return decoded
    if output_range == "unit":
        return torch.clamp((decoded + 1.0) * 0.5, 0.0, 1.0)
    raise ValueError(f"Unsupported output_range '{output_range}'. Expected 'normalized' or 'unit'.")


