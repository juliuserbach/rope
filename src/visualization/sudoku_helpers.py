import torch


def add_sudoku_grid_borders(
    image: torch.Tensor,
    border_thickness: int = 1,
    alpha: float = 1.0,
) -> torch.Tensor:
    """
    Draw a 9x9 Sudoku grid overlay on `image`.

    Parameters
    - image: Tensor[B, C, H, W]
    - border_thickness: base thickness in pixels for minor lines
    - alpha: blending factor for overlay (0 = no change, 1 = full overlay color)

    Returns
    - Tensor same shape/dtype as `image` with grid blended on top.
    """
    # get image dimensions
    batch_size, channels, height, width = image.shape
    assert height == width, "Image must be square"

    grid_size = 9
    cell_size = max(1, height // grid_size)
    sub_grid_size = 3

    device = image.device
    orig_dtype = image.dtype

    # build a 2D mask for the grid lines (H x W)
    mask2d = torch.zeros((height, width), dtype=torch.bool, device=device)

    # compute row and column lines (grid_size+1 boundaries)
    for k in range(grid_size + 1):
        # row positions
        row_pos = min(k * cell_size, height - 1)
        thickness = border_thickness * (2 if (k % sub_grid_size == 0) else 1)
        half = thickness // 2
        r_start = max(0, row_pos - half)
        r_end = min(height, r_start + thickness)
        if r_start < r_end:
            mask2d[r_start:r_end, :] = True

        # column positions
        col_pos = min(k * cell_size, width - 1)
        c_start = max(0, col_pos - half)
        c_end = min(width, c_start + thickness)
        if c_start < c_end:
            mask2d[:, c_start:c_end] = True

    # expand mask to (B, C, H, W)
    mask = mask2d.unsqueeze(0).unsqueeze(0).expand(batch_size, channels, height, width)
    mask_f = mask.float()

    # work in float for blending
    img = image.float()

    # overlay color: black by default (0.0). Match channels if needed.
    overlay_color = torch.zeros((1, channels, 1, 1), device=device, dtype=img.dtype)

    # perform alpha blending only where mask is True
    a = float(alpha)
    out = img * (1.0 - mask_f * a) + overlay_color * (mask_f * a)

    # cast back to original dtype
    return out.to(orig_dtype)
