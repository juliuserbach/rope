import math
from typing import Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from jaxtyping import Integer, Bool
from src import mnist_sudoku_evaluation
from src.utils import decode



class GreedyPolicy(nn.Module):

    def __init__(self, classifier_path: str, device: torch.device) -> None:
        super().__init__()
        self.evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
            classifier_path=classifier_path,
            device=device,
        )

    def _find_sudoku_neighbors(
        self,
        grid: torch.Tensor,
    ) -> torch.BoolTensor:
        """
        Build a mask of digits that are already used in the row/column/sub-grid
        for every cell in the Sudoku.

        Returns:
            Bool tensor of shape (batch, grid_size, grid_size, grid_size) where the
            last dimension flags which digits (1..grid_size) are present nearby.
        """
        batch, grid_size, _ = grid.shape
        sub_grid = int(math.sqrt(grid_size))
        if sub_grid * sub_grid != grid_size:
            raise ValueError(f"grid_size {grid_size} must be a perfect square for Sudoku.")

        valid = (grid > 0) & (grid <= grid_size)
        digits = grid.clamp(min=1, max=grid_size) - 1  # zero-indexed
        onehot = F.one_hot(digits, num_classes=grid_size).to(torch.bool) & valid.unsqueeze(-1)

        row_used = onehot.any(dim=2)  # (B, G, D)
        col_used = onehot.any(dim=1)  # (B, G, D)

        boxes = onehot.view(batch, sub_grid, sub_grid, sub_grid, sub_grid, grid_size)
        boxes = boxes.permute(0, 1, 3, 2, 4, 5)
        box_used = boxes.any(dim=(3, 4))  # (B, sub, sub, D)
        box_used_expanded = box_used.repeat_interleave(sub_grid, dim=1).repeat_interleave(sub_grid, dim=2)

        neighbors = (
            row_used.unsqueeze(2)  # broadcast across cols
            | col_used.unsqueeze(1)  # broadcast across rows
            | box_used_expanded
        )
        return neighbors

    def _find_candidates(
            self, 
            mask: torch.BoolTensor
    ) -> torch.Tensor:
        """
        Return indices for each true position in the mask.
        """
        mask = mask.to(torch.bool)
        batch_size, grid_size, _ = mask.shape
        max_candidates = mask.view(batch_size, -1).sum(dim=1).max().item()
        if max_candidates == 0:
            return torch.zeros(batch_size, 0, 2, device=mask.device, dtype=torch.long)

        indices = torch.full(
            (batch_size, int(max_candidates), 2),
            -1,
            device=mask.device,
            dtype=torch.long,
        )
        for b in range(batch_size):
            coords = torch.nonzero(mask[b], as_tuple=False)
            if coords.numel() > 0:
                indices[b, : coords.size(0)] = coords
        return indices

    @torch.no_grad()
    def select_actions(
        self,
        sudoku_grid: torch.Tensor,
        mask: torch.BoolTensor,
    ):
        """
        Given a (possibly multi-channel) Sudoku image and a mask over missing cells,
        return flattened patch indices that have the lowest number of valid digit candidates.
        """
        if sudoku_grid.dim() == 3:
            grid_for_classifier = sudoku_grid.unsqueeze(1)  # B,1,H,W
        elif sudoku_grid.dim() == 4:
            if sudoku_grid.size(1) == 1:
                grid_for_classifier = sudoku_grid
            else:
                grid_for_classifier = sudoku_grid[:, :1]  # use first channel if multi-channel
        else:
            raise ValueError(f"Unexpected sudoku_grid shape {sudoku_grid.shape}")

        pred_digits = self.evaluator.classify_digits(grid_for_classifier.float())
        # shape: (batch, grid_size, grid_size)

        if mask.dim() == 2:
            grid_size = pred_digits.shape[-1]
            mask_grid = mask.view(mask.shape[0], grid_size, grid_size)
        elif mask.dim() == 3:
            mask_grid = mask
        else:
            raise ValueError(f"Unexpected mask shape {mask.shape}; expected 2D or 3D.")

        mask_grid = mask_grid.to(torch.bool)
        grid_size = pred_digits.shape[-1]
        batch_size = pred_digits.shape[0]

        # treat masked cells as empty so they do not constrain neighbors
        observed_grid = pred_digits.masked_fill(mask_grid, 0)

        neighbor_mask = self._find_sudoku_neighbors(observed_grid)

        big = grid_size + 1
        candidates_per_cell = (~neighbor_mask).sum(dim=-1)  # (B, G, G)
        candidates_per_cell = candidates_per_cell.masked_fill(~mask_grid, big)
        flat_counts = candidates_per_cell.view(batch_size, -1)  # (B, N)
        min_per_batch = flat_counts.min(dim=1, keepdim=True).values
        tie_mask = flat_counts == min_per_batch  # (B, N)

        # sample uniformly among ties per batch without Python loops
        probs = tie_mask.float()
        probs = probs / probs.sum(dim=1, keepdim=True)
        sampled = torch.multinomial(probs, num_samples=1).squeeze(1)
        actions = sampled.to(torch.long)

        return actions


class GreedySudokuPlanner(nn.Module):
    """
    Hand-crafted policy compatible with the standard planner interface.

    Reconstructs the current Sudoku canvas from generated patches, classifies
    digits with the MNIST classifier, and selects a patch from the missing cells
    that has the fewest valid digit candidates.
    """

    def __init__(
        self,
        classifier_path: str,
        device: torch.device,
        patch_size: int,
        *,
        grid_size: int | None = None,
        vae: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.grid_size = int(grid_size) if grid_size is not None else None
        self.vae = vae
        self.greedy = GreedyPolicy(classifier_path=classifier_path, device=device)
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def _scatter_history(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        num_patches: int,
    ) -> torch.Tensor:
        """
        Place generated patches into their canonical canvas slots.
        """
        batch, _, dim_patch = history.shape
        canvas = torch.zeros(
            batch,
            num_patches,
            dim_patch,
            device=history.device,
            dtype=history.dtype,
        )
        if history.numel() == 0:
            return canvas
        batch_idx = torch.arange(batch, device=history.device).unsqueeze(1)
        canvas[batch_idx, history_idx] = history
        return canvas

    def _unpatchify(
        self,
        canvas: torch.Tensor,
        grid_size: int,
    ) -> torch.Tensor:
        """
        Inverse of patchify: turn a (B, N, dim_patch) canvas back into images.
        """
        batch, num_patches, dim_patch = canvas.shape
        patch_area = self.patch_size * self.patch_size
        if dim_patch % patch_area != 0:
            raise ValueError("dim_patch must be divisible by patch area.")
        channels = dim_patch // patch_area

        canvas = canvas.view(batch, grid_size, grid_size, channels, self.patch_size, self.patch_size)
        # (B, C, H, W)
        images = canvas.permute(0, 3, 1, 4, 2, 5).reshape(
            batch, channels, grid_size * self.patch_size, grid_size * self.patch_size
        )
        return images

    def forward(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        candidate_mask: torch.Tensor,
        condition: torch.Tensor | None,
        *,
        history_mask: torch.Tensor | None = None,
        n_queries: int = 1,
        cache=None,
        **_: Any,
    ) -> tuple[Categorical, torch.Tensor]:
        # reshape and sanity checks
        candidate_mask = candidate_mask.to(device=history.device, dtype=torch.bool)
        if candidate_mask.dim() != 2:
            raise ValueError(f"candidate_mask must be (B, N); got {candidate_mask.shape}")
        batch, num_patches = candidate_mask.shape
        if not candidate_mask.any(dim=1).all():
            raise RuntimeError("GreedySudokuPlanner received a state with no available actions.")

        grid_size = self.grid_size or int(round(math.sqrt(num_patches)))
        if grid_size * grid_size != num_patches:
            raise ValueError("Number of patches must form a square grid.")

        canvas = self._scatter_history(history, history_idx, num_patches)
        sudoku_grid = self._unpatchify(canvas, grid_size).float()
        if self.vae is not None:
            sudoku_grid = decode(self.vae, sudoku_grid, output_range="unit")

        # build mask over missing cells
        mask_grid = candidate_mask.view(batch, grid_size, grid_size)
        actions = self.greedy.select_actions(sudoku_grid, mask_grid)

        logits = torch.full(
            (batch, num_patches),
            float("-inf"),
            device=history.device,
            dtype=torch.float32,
        )
        logits = logits + self.logit_bias
        batch_idx = torch.arange(batch, device=history.device)
        logits[batch_idx, actions.clamp(min=0)] = 0.0  # deterministic pick

        dist = Categorical(logits=logits)
        value = torch.zeros(batch, device=history.device, dtype=torch.float32)
        return dist, value
