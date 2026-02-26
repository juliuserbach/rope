

from functools import cache
from jaxtyping import Bool, Float, Integer
import torch
from torch import nn, Tensor
import torch.nn.functional as F
from src.vae import VAE

_SUDOKU_SIZE = 9
_SUDOKU_CELL_COUNT = _SUDOKU_SIZE * _SUDOKU_SIZE
_SUDOKU_BOX = 3
_SUDOKU_FULL_MASK = (1 << _SUDOKU_SIZE) - 1
_SUDOKU_ROW = [i // _SUDOKU_SIZE for i in range(_SUDOKU_CELL_COUNT)]
_SUDOKU_COL = [i % _SUDOKU_SIZE for i in range(_SUDOKU_CELL_COUNT)]
_SUDOKU_BOX_INDEX = [
    (_SUDOKU_ROW[i] // _SUDOKU_BOX) * _SUDOKU_BOX + (_SUDOKU_COL[i] // _SUDOKU_BOX)
    for i in range(_SUDOKU_CELL_COUNT)
]


def _grid_to_flat_list(grid: torch.Tensor | list[list[int]] | list[int]) -> list[int]:
    if torch.is_tensor(grid):
        flat = grid.detach().to("cpu", dtype=torch.long).view(-1).tolist()
    elif isinstance(grid, list):
        if grid and isinstance(grid[0], list):
            flat = [int(val) for row in grid for val in row]
        else:
            flat = [int(val) for val in grid]
    else:
        raise TypeError("Grid must be a tensor or list.")
    if len(flat) != _SUDOKU_CELL_COUNT:
        raise ValueError(f"Expected {_SUDOKU_CELL_COUNT} cells, got {len(flat)}.")
    return flat


def enumerate_sudoku_solutions(
    grid: torch.Tensor | list[list[int]] | list[int],
    *,
    limit: int = 6,
) -> tuple[list[list[int]], bool]:
    """Enumerate up to ``limit`` solutions for a given Sudoku puzzle.

    Returns:
        solutions: list of flat 81-element grids.
        truncated: True if the solver hit the solution limit.
    """
    if limit <= 0:
        raise ValueError("limit must be a positive integer.")
    flat = _grid_to_flat_list(grid)

    row_mask = [0] * _SUDOKU_SIZE
    col_mask = [0] * _SUDOKU_SIZE
    box_mask = [0] * _SUDOKU_SIZE
    empties: list[int] = []

    for idx, value in enumerate(flat):
        if value == 0:
            empties.append(idx)
            continue
        if value < 1 or value > _SUDOKU_SIZE:
            return [], False
        bit = 1 << (value - 1)
        row = _SUDOKU_ROW[idx]
        col = _SUDOKU_COL[idx]
        box = _SUDOKU_BOX_INDEX[idx]
        if row_mask[row] & bit or col_mask[col] & bit or box_mask[box] & bit:
            return [], False
        row_mask[row] |= bit
        col_mask[col] |= bit
        box_mask[box] |= bit

    solutions: list[list[int]] = []
    truncated = False

    def backtrack() -> None:
        nonlocal truncated
        if len(solutions) >= limit:
            truncated = True
            return
        if not empties:
            solutions.append(flat.copy())
            return

        min_index = -1
        min_mask = 0
        min_count = _SUDOKU_SIZE + 1
        for i, idx in enumerate(empties):
            row = _SUDOKU_ROW[idx]
            col = _SUDOKU_COL[idx]
            box = _SUDOKU_BOX_INDEX[idx]
            used = row_mask[row] | col_mask[col] | box_mask[box]
            cand_mask = _SUDOKU_FULL_MASK & ~used
            if cand_mask == 0:
                return
            count = cand_mask.bit_count()
            if count < min_count:
                min_count = count
                min_index = i
                min_mask = cand_mask
                if count == 1:
                    break

        idx = empties.pop(min_index)
        row = _SUDOKU_ROW[idx]
        col = _SUDOKU_COL[idx]
        box = _SUDOKU_BOX_INDEX[idx]
        mask = min_mask
        while mask:
            bit = mask & -mask
            mask ^= bit
            value = bit.bit_length()
            flat[idx] = value
            row_mask[row] |= bit
            col_mask[col] |= bit
            box_mask[box] |= bit
            backtrack()
            row_mask[row] ^= bit
            col_mask[col] ^= bit
            box_mask[box] ^= bit
            flat[idx] = 0
            if truncated:
                break

        empties.insert(min_index, idx)

    backtrack()
    return solutions, truncated


class MNISTClassifier(nn.Module): 
    def __init__(self) -> None: 
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1) 
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) 
        self.pool = nn.MaxPool2d(2, 2) 
        self.dropout1 = nn.Dropout2d(0.25) 
        self.dropout2 = nn.Dropout2d(0.5) 
        self.fc1 = nn.Linear(64 * 7 * 7, 128) 
        self.fc2 = nn.Linear(128, 10) 
  
    def forward(
        self, 
        x: Float[Tensor, "batch 1 height width"]
    ) -> Float[Tensor, "batch 10"]: 
        x = self.pool(F.relu(self.conv1(x))) 
        x = self.dropout1(x) 
        x = self.pool(F.relu(self.conv2(x))) 
        x = self.dropout2(x) 
        x = x.view(-1, 64 * 7 * 7) 
        x = F.relu(self.fc1(x)) 
        x = self.fc2(x) 
        return x


_LATENT_CLASSIFIER_CACHE: dict[tuple[str, str], tuple[nn.Module, VAE]] = {}


def _is_latent_classifier_checkpoint(checkpoint: object) -> bool:
    return (
        isinstance(checkpoint, dict)
        and "state_dict" in checkpoint
        and "model_name" in checkpoint
    )


def _build_latent_classifier(
    model_name: str,
    input_dim: int,
    num_classes: int,
) -> nn.Module:
    if model_name == "linear":
        return nn.Linear(input_dim, num_classes)
    if model_name == "mlp_small":
        return nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )
    if model_name == "mlp_large":
        return nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes),
        )
    raise ValueError(f"Unknown latent classifier model_name '{model_name}'.")


def _get_latent_classifier_bundle(
    classifier_path: str,
    device: torch.device,
    checkpoint: dict | None = None,
) -> tuple[nn.Module, VAE]:
    cache_key = (str(classifier_path), str(device))
    cached = _LATENT_CLASSIFIER_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if checkpoint is None:
        checkpoint = torch.load(str(classifier_path), map_location="cpu")
    if not _is_latent_classifier_checkpoint(checkpoint):
        raise ValueError(f"{classifier_path} is not a latent classifier checkpoint.")

    model_name = str(checkpoint["model_name"])
    input_dim = int(checkpoint["input_dim"])
    num_classes = int(checkpoint.get("num_classes", 10))
    classifier = _build_latent_classifier(model_name, input_dim, num_classes)
    classifier.load_state_dict(checkpoint["state_dict"], strict=True)
    classifier.eval().to(device)

    vae_checkpoint = checkpoint.get(
        "vae_checkpoint",
        "pretrained_models/vae/mnist_vae.pt",
    )
    vae = VAE.from_checkpoint(str(vae_checkpoint))
    vae.eval().to(device)
    for param in vae.parameters():
        param.requires_grad_(False)

    _LATENT_CLASSIFIER_CACHE[cache_key] = (classifier, vae)
    return classifier, vae


@cache
def get_classifier(
    model_path: str,
    device: torch.device,
) -> MNISTClassifier:
    classifier = MNISTClassifier()
    classifier.load_state_dict(
        torch.load(model_path, map_location="cpu", weights_only=True), 
        strict=False
    )
    classifier.eval()
    return classifier.to(device)


class MNISTSudokuEvaluation:
    """
    Class to evaluate MNIST Sudoku predictions.
    Functionalities:
    1. Load a pre-trained MNIST classifier.
    2. Classify individual MNIST digit images for each patch in the Sudoku grid. (takes care of 0 predictions as there are no 0 digits in Sudoku)
    3. check Sudoku validity of the predicted grid.
    """
    def __init__(
        self,
        classifier_path: str,
        device: torch.device,
    ) -> None:
        checkpoint = torch.load(classifier_path, map_location="cpu")
        if _is_latent_classifier_checkpoint(checkpoint):
            self.classifier = None
            self.latent_classifier, self.latent_vae = _get_latent_classifier_bundle(
                classifier_path,
                device,
                checkpoint=checkpoint,
            )
            self.latent_input_dim = int(checkpoint["input_dim"])
            scale = getattr(self.latent_vae, "scale_factor", None)
            if scale is None:
                scale = getattr(self.latent_vae, "scaling_factor", None)
            if scale is None:
                scale = 1.0
            self.latent_scale_factor = float(scale)
            self.uses_latent_classifier = True
        else:
            self.classifier = get_classifier(classifier_path, device)
            self.latent_classifier = None
            self.latent_vae = None
            self.latent_input_dim = None
            self.latent_scale_factor = None
            self.uses_latent_classifier = False

    def _logits_to_digits(
        self,
        logits: Float[Tensor, "batch 10"],
        batch_size: int,
        grid_height: int,
        grid_width: int,
    ) -> Integer[Tensor, "batch grid_height grid_width"]:
        idx = torch.topk(logits, k=2, dim=1).indices
        pred = idx[:, 0]
        # Replace zero predictions with second most probable number
        zero_mask = pred == 0
        pred[zero_mask] = idx[zero_mask, 1]
        return pred.reshape(batch_size, grid_height, grid_width)

    @torch.no_grad()
    def classify_latents(
        self,
        latents: Float[Tensor, "batch channels height width"],
    ) -> Integer[Tensor, "batch grid_height grid_width"]:
        if self.latent_classifier is None:
            raise RuntimeError("Latent classifier is not initialized.")
        if latents.ndim != 4:
            raise ValueError(
                f"Expected 4D latent tensor, got shape {tuple(latents.shape)}."
            )
        if self.latent_input_dim is None:
            raise RuntimeError("Latent classifier input dimension is unavailable.")
        if latents.shape[1] == self.latent_input_dim:
            latent_grid = latents
        elif latents.shape[-1] == self.latent_input_dim:
            latent_grid = latents.permute(0, 3, 1, 2).contiguous()
        else:
            raise ValueError(
                f"Latent channels ({latents.shape[1]} or {latents.shape[-1]}) "
                f"do not match classifier input dim ({self.latent_input_dim})."
            )
        batch_size, channels, grid_h, grid_w = latent_grid.shape
        if grid_h != grid_w:
            raise ValueError(
                f"Expected square latent grid, got ({grid_h}, {grid_w})."
            )
        scale = self.latent_scale_factor if self.latent_scale_factor is not None else 1.0
        latent_grid = latent_grid / scale
        latent_grid = latent_grid.to(next(self.latent_classifier.parameters()).device)
        z = latent_grid.permute(0, 2, 3, 1).reshape(-1, channels)
        logits: Float[Tensor, "batch 10"] = self.latent_classifier(z)
        return self._logits_to_digits(logits, batch_size, grid_h, grid_w)

    @torch.no_grad()
    def classify_digits(
        self,
        samples: Float[Tensor, "batch 1 height width"]
    ) -> Integer[Tensor, "batch grid_height grid_width"]:
        batch_size = samples.shape[0]
        grid_size = 9
        tile_shape = (samples.shape[-2] // grid_size, samples.shape[-1] // grid_size)
        tiles = samples.unfold(2, tile_shape[0], tile_shape[0])\
            .unfold(3, tile_shape[1], tile_shape[1]).reshape(-1, 1, *tile_shape)
        if self.latent_classifier is not None and self.latent_vae is not None:
            # Latent classifier expects inputs normalized to [-1, 1].
            tiles = tiles * 2.0 - 1.0
            tiles = tiles.to(next(self.latent_vae.parameters()).device)
            posterior = self.latent_vae.encode(tiles)
            if hasattr(posterior, "mean"):
                z = posterior.mean
            elif hasattr(posterior, "sample"):
                z = posterior.sample()
            elif isinstance(posterior, (tuple, list)):
                z = posterior[0]
            else:
                z = posterior
            z = z.view(z.size(0), -1)
            logits: Float[Tensor, "batch 10"] = self.latent_classifier(z)
        else:
            logits = self.classifier(tiles)
        return self._logits_to_digits(logits, batch_size, grid_size, grid_size)

    @staticmethod
    def _is_sudoku_solvable(flat_grid: list[int]) -> bool:
        if len(flat_grid) != _SUDOKU_CELL_COUNT:
            raise ValueError(f"Expected {_SUDOKU_CELL_COUNT} cells, got {len(flat_grid)}.")

        row_mask = [0] * _SUDOKU_SIZE
        col_mask = [0] * _SUDOKU_SIZE
        box_mask = [0] * _SUDOKU_SIZE
        empties = []

        for idx, value in enumerate(flat_grid):
            if value == 0:
                empties.append(idx)
                continue
            if value < 1 or value > _SUDOKU_SIZE:
                return False
            bit = 1 << (value - 1)
            row = _SUDOKU_ROW[idx]
            col = _SUDOKU_COL[idx]
            box = _SUDOKU_BOX_INDEX[idx]
            if row_mask[row] & bit or col_mask[col] & bit or box_mask[box] & bit:
                return False
            row_mask[row] |= bit
            col_mask[col] |= bit
            box_mask[box] |= bit

        if not empties:
            return True

        def backtrack() -> bool:
            if not empties:
                return True
            min_index = -1
            min_mask = 0
            min_count = _SUDOKU_SIZE + 1
            for i, idx in enumerate(empties):
                row = _SUDOKU_ROW[idx]
                col = _SUDOKU_COL[idx]
                box = _SUDOKU_BOX_INDEX[idx]
                used = row_mask[row] | col_mask[col] | box_mask[box]
                cand_mask = _SUDOKU_FULL_MASK & ~used
                if cand_mask == 0:
                    return False
                count = cand_mask.bit_count()
                if count < min_count:
                    min_count = count
                    min_index = i
                    min_mask = cand_mask
                    if count == 1:
                        break

            idx = empties.pop(min_index)
            row = _SUDOKU_ROW[idx]
            col = _SUDOKU_COL[idx]
            box = _SUDOKU_BOX_INDEX[idx]
            mask = min_mask
            while mask:
                bit = mask & -mask
                mask ^= bit
                row_mask[row] |= bit
                col_mask[col] |= bit
                box_mask[box] |= bit
                if backtrack():
                    return True
                row_mask[row] ^= bit
                col_mask[col] ^= bit
                box_mask[box] ^= bit

            empties.insert(min_index, idx)
            return False

        return backtrack()

    @torch.no_grad()
    def is_solvable_sudoku(
        self,
        pred: Integer[Tensor, "batch grid_size grid_size"],
        pred_mask: Bool[Tensor, "batch grid_size grid_size"] | None = None,
    ) -> torch.BoolTensor:
        if pred.dim() == 2:
            pred = pred.unsqueeze(0)

        if pred_mask is None:
            mask = torch.ones_like(pred, dtype=torch.bool)
        else:
            mask = pred_mask.to(torch.bool)
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            if mask.shape != pred.shape:
                raise ValueError(
                    f"pred_mask shape {mask.shape} must match pred shape {pred.shape}."
                )

        grid = torch.where(mask, pred, torch.zeros_like(pred))
        flat_grids = grid.detach().to("cpu", dtype=torch.long).view(pred.shape[0], -1).tolist()
        results = [self._is_sudoku_solvable(flat) for flat in flat_grids]
        return torch.tensor(results, device=pred.device, dtype=torch.bool)

    @torch.no_grad()
    def is_valid_sudoku(
        self,
        pred: Integer[Tensor, "batch grid_size grid_size"]
    ) -> torch.BoolTensor:
        valid, _, _ = self._sudoku_distance_and_mask(pred - 1)
        return valid

    @torch.no_grad()
    def is_valid_partial_sudoku(
        self,
        pred: Integer[Tensor, "batch grid_size grid_size"],
        pred_mask: Bool[Tensor, "batch grid_size grid_size"] | None = None,
    ) -> torch.BoolTensor:
        if pred.dim() == 2:
            pred = pred.unsqueeze(0)

        if pred_mask is None:
            mask = None
        else:
            mask = pred_mask.to(torch.bool)
            if mask.dim() == 2:
                mask = mask.unsqueeze(0)
            if mask.shape != pred.shape:
                raise ValueError(
                    f"pred_mask shape {mask.shape} must match pred shape {pred.shape}."
                )

        valid, _, _ = self._sudoku_distance_and_mask(pred - 1, pred_mask=mask)
        return valid

    @torch.no_grad()
    def is_valid_sudoku_with_mask(
        self,
        pred: Integer[Tensor, "batch grid_size grid_size"],
    ) -> tuple[torch.BoolTensor, Bool[Tensor, "batch grid_size grid_size"], torch.Tensor]:
        valid, invalid_mask, dist = self._sudoku_distance_and_mask(pred - 1)
        return valid, invalid_mask, dist

    def visualize_predictions(
        self,
        samples: Float[Tensor, "batch channels height width"],
        predictions: Integer[Tensor, "batch grid grid"],
        givens: Integer[Tensor, "batch grid grid"],
        *,
        include_invalid_conflicts: bool = True,
        border_color: tuple[float, float, float] = (1.0, 0.0, 0.0),
        border_thickness: int = 2,
    ) -> Float[Tensor, "batch 3 height width"]:
        """
        Overlay red borders on cells where the model violates Sudoku constraints or overwrites givens.

        Args:
            samples: Canvas that contains the rendered Sudoku grid (values in [-1, 1] or [0, 1]).
            predictions: Predicted digits in [1, 9].
            givens: Ground-truth givens (0 for blank cells).
            include_invalid_conflicts: Whether to also highlight Sudoku-constraint violations.
        Returns:
            RGB tensor ready for visualization.
        """
        if samples.dim() != 4:
            raise ValueError(f"Expected 4D tensor for samples, got shape {samples.shape}")
        if predictions.shape != givens.shape:
            raise ValueError("Predictions and givens must share the same shape.")

        base = samples.float()

        if base.size(1) == 1:
            base = base.repeat(1, 3, 1, 1)
        elif base.size(1) != 3:
            raise ValueError("Visualization expects 1 or 3 channel inputs.")

        givens = givens.to(predictions.device)
        givens_mask = givens > 0
        wrong_given_mask = givens_mask & (predictions != givens)

        invalid_mask: Bool[Tensor, "batch grid grid"] | None = None
        if include_invalid_conflicts:
            _, invalid_mask, _ = self.is_valid_sudoku_with_mask(predictions)

        highlight_mask = wrong_given_mask
        if invalid_mask is not None:
            highlight_mask = highlight_mask | invalid_mask
        highlight_mask = highlight_mask.to(base.device)

        return self._draw_red_borders(
            base,
            highlight_mask,
            border_color=border_color,
            border_thickness=border_thickness,
        )

    def _sudoku_distance_and_mask(
        self,
        pred_zero_indexed: Integer[Tensor, "batch grid grid"],
        pred_mask: Bool[Tensor, "batch grid grid"] | None = None,
    ) -> tuple[torch.BoolTensor, Bool[Tensor, "batch grid grid"], torch.Tensor]:
        batch_size, grid_size, _ = pred_zero_indexed.shape
        device = pred_zero_indexed.device
        sub_grid = round(grid_size ** 0.5)
        digits = pred_zero_indexed.clamp(min=0, max=grid_size - 1).long()
        mask = torch.ones_like(digits, dtype=torch.bool) if pred_mask is None else pred_mask.to(torch.bool)

        ones = mask.to(torch.long)
        row_counts = torch.zeros(
            (batch_size, grid_size, grid_size),
            device=device,
            dtype=torch.long,
        )
        row_counts.scatter_add_(dim=2, index=digits, src=ones)
        row_dup = (row_counts - 1).clamp_min(0)
        row_invalid = row_counts.gather(dim=2, index=digits) > 1

        digits_t = digits.transpose(1, 2)
        mask_t = mask.transpose(1, 2)
        col_counts = torch.zeros_like(row_counts)
        col_counts.scatter_add_(dim=2, index=digits_t, src=mask_t.to(torch.long))
        col_dup = (col_counts - 1).clamp_min(0)
        col_invalid = col_counts.gather(dim=2, index=digits_t).transpose(1, 2) > 1

        grids = digits.view(batch_size, sub_grid, sub_grid, sub_grid, sub_grid)
        grids = grids.permute(0, 1, 3, 2, 4).reshape(batch_size, grid_size, sub_grid * sub_grid)
        grid_mask = mask.view(batch_size, sub_grid, sub_grid, sub_grid, sub_grid)
        grid_mask = grid_mask.permute(0, 1, 3, 2, 4).reshape(batch_size, grid_size, sub_grid * sub_grid)
        grid_counts = torch.zeros_like(row_counts)
        grid_counts.scatter_add_(
            dim=2,
            index=grids,
            src=grid_mask.to(torch.long),
        )
        grid_dup = (grid_counts - 1).clamp_min(0)
        grid_invalid = grid_counts.gather(
            dim=2, index=grids
        ).view(
            batch_size, sub_grid, sub_grid, sub_grid, sub_grid
        ).permute(0, 1, 3, 2, 4).reshape(batch_size, grid_size, grid_size) > 1

        dist = row_dup.sum(dim=(1, 2)) + col_dup.sum(dim=(1, 2)) + grid_dup.sum(dim=(1, 2))
        invalid_mask = mask & (row_invalid | col_invalid | grid_invalid)
        valid = dist == 0
        return valid, invalid_mask, dist

    @staticmethod
    def _draw_red_borders(
        image: Float[Tensor, "batch 3 height width"],
        highlight_mask: Bool[Tensor, "batch grid grid"],
        *,
        border_color: tuple[float, float, float],
        border_thickness: int,
    ) -> Float[Tensor, "batch 3 height width"]:
        if border_thickness <= 0:
            raise ValueError("border_thickness must be positive.")

        if not highlight_mask.any():
            return image

        batch, _, height, width = image.shape
        grid_size = highlight_mask.shape[-1]
        step_h = height / grid_size
        step_w = width / grid_size
        color = torch.tensor(border_color, dtype=image.dtype, device=image.device).view(3, 1, 1)
        result = image.clone()

        for b in range(batch):
            cells = torch.nonzero(highlight_mask[b], as_tuple=False)
            if cells.numel() == 0:
                continue
            for row, col in cells.tolist():
                top = int(round(row * step_h))
                bottom = int(round((row + 1) * step_h))
                left = int(round(col * step_w))
                right = int(round((col + 1) * step_w))
                bottom = min(height, max(top + 1, bottom))
                right = min(width, max(left + 1, right))

                t = min(border_thickness, bottom - top)
                w = min(border_thickness, right - left)

                result[b, :, top : top + t, left:right] = color
                result[b, :, bottom - t : bottom, left:right] = color
                result[b, :, top:bottom, left : left + w] = color
                result[b, :, top:bottom, right - w : right] = color

        return result
