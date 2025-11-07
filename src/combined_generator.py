"""
Utility to run a planner-guided generator for inference or iterative sampling.
"""

import math
from typing import List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from src.policy import PointerPlanner
from src.decoder_generator import ArbitraryOrderGenerator, DecoderKVCache


# We'll keep a minimal, explicit state as a plain dict to avoid dataclasses and
# to reduce memory duplication. State keys:
#   'history'    -> (B, L, dim_patch) sequence of generated patches in order
#   'history_idx'-> (B, L) indices of those patches in canonical spatial order
#   'mask'       -> (B, N_patches) bool mask (True = available/not generated)
#   'condition'  -> optional class labels tensor (B,)



class CombinedGenerator(torch.nn.Module):
    """Wraps a planner and generator to provide high-level sampling helpers."""

    def __init__(self, planner: PointerPlanner, generator: ArbitraryOrderGenerator):
        super().__init__()
        self.planner = planner
        self.generator = generator

        self.num_patches = int(generator.N_patches)
        self.dim_patch = int(generator.dim_patch)
        self.dim_latent = int(generator.dim_latent)
        self.patch_size = int(generator.patch_size)

        patch_area = self.patch_size * self.patch_size
        if self.dim_patch % patch_area != 0:
            raise ValueError("Generator patch dimension is not divisible by patch area.")
        self.num_channels = self.dim_patch // patch_area

        grid = int(round(math.sqrt(self.num_patches)))
        if grid * grid != self.num_patches:
            raise ValueError("Number of patches must form a square grid for unpatchify.")
        self.grid_size = grid
        self.height = grid * self.patch_size
        self.width = grid * self.patch_size

    @property
    def device(self) -> torch.device:
        return next(self.generator.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.generator.parameters()).dtype

    def create_state(self, batch_size: int, condition: Optional[Sequence[int] | int | Tensor] = None) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Create an initial tuple state: (history, history_idx, mask, condition).

        history: empty generated patches in generation order (B, L, dim_patch)
        history_idx: indices of those patches in canonical spatial order (B, L)
        mask: bool mask (B, N_patches) True = available/not generated
        condition: optional (B,) class labels tensor
        """
        cond_tensor = self._prepare_condition(condition, batch_size)

        history = torch.empty(batch_size, 0, self.dim_patch, device=self.device, dtype=self.dtype)
        history_idx = torch.empty(batch_size, 0, dtype=torch.long, device=self.device)
        mask = torch.ones(batch_size, self.num_patches, dtype=torch.bool, device=self.device)

        return history, history_idx, mask, cond_tensor

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        condition: Optional[Sequence[int] | int | Tensor] = None,
        *,
        greedy: bool = False,
        return_state: bool = False,
        record_steps: bool = False,
    ) -> Tuple[Tensor, Optional[Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]], Optional[List[Tuple[Tensor, Tensor, torch.distributions.Categorical]]]]:
        """Sample full images. Returns (images, state_or_None, steps_or_None).

        steps are a list of tuples (indices, patch, distribution).
        The state returned (if requested) is the same tuple produced by create_state.
        """
        # create kv cache
        self.generator.init_kv_cache(batch_size)
        state = self.create_state(batch_size, condition)
        steps: List[Tuple[Tensor, Tensor, torch.distributions.Categorical]] = []

        for _ in range(self.num_patches):
            _, _, mask, _ = state
            if not mask.any(dim=1).all():
                break
            state, step = self.generate_next(state, greedy=greedy)
            if record_steps:
                steps.append(step)

        # Build canonical canvas from history lazily and unpatchify
        history, history_idx, _, _ = state
        canvas = self.get_canvas_from_history(history, history_idx)
        images = self.generator.unpatchify(canvas, self.patch_size, self.height, self.width)
        out_state = state if return_state else None
        out_steps = steps if record_steps else None
        return images, out_state, out_steps

    def generate_next(self, state: Tuple[Tensor, Tensor, Tensor, Optional[Tensor]], *, greedy: bool = False, kv_cache: Optional[DecoderKVCache]=None) -> Tuple[Tuple[Tensor, Tensor, Tensor, Optional[Tensor]], Tuple[Tensor, Tensor, torch.distributions.Categorical]]:
        """Given a state tuple, predict the next patch and return (new_state, step).

        new_state is the updated (history, history_idx, mask, condition).
        step is (indices, patch, distribution).
        """
        history, history_idx, mask, condition = state

        if history.shape[0] == 0:
            # empty batch is probably a user error
            raise ValueError("State appears empty; did you pass an unexpected tensor?")

        if not mask.any(dim=1).all():
            raise RuntimeError("No available patches left to generate.")

        candidate_mask = mask
        distribution, _ = self.planner(
            history=history,
            history_idx=history_idx,
            candidate_mask=candidate_mask,
            condition=condition,
            history_mask=None,
        )

        if greedy:
            indices = torch.argmax(distribution.probs, dim=-1, keepdim=True)
        else:
            sampled = distribution.sample()
            indices = sampled.unsqueeze(-1)

        patches, _ = self.generator.generate(
            history=history,
            history_idx=history_idx,
            query_idx=indices,
            condition=condition,
            cache=kv_cache,
        )

        if patches.ndim != 3:
            raise RuntimeError("Generator returned unexpected patch shape.")

        # Append to history and history_idx
        new_history = torch.cat([history, patches], dim=1)
        new_history_idx = torch.cat([history_idx, indices.long()], dim=1)

        # update mask: set selected indices to False
        batch_range = torch.arange(indices.shape[0], device=indices.device)
        flat_idx = indices.squeeze(-1)
        new_mask = mask.clone()
        new_mask[batch_range, flat_idx] = False

        new_state = (new_history, new_history_idx, new_mask, condition)
        step = (indices, patches, distribution)
        return new_state, step

    def get_canvas_from_history(self, history: Tensor, history_idx: Tensor) -> Tensor:
        """Scatter `history` (B, L, dim_patch) into canonical canvas (B, N_patches, dim_patch)."""
        return self.generator.scatter_to_canonical(history, history_idx)

    def get_image(self, state: Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]) -> Tensor:
        history, history_idx, _, _ = state
        canvas = self.get_canvas_from_history(history, history_idx)
        return self.generator.unpatchify(canvas, self.patch_size, self.height, self.width)

    def _prepare_condition(
        self,
        condition: Optional[Sequence[int] | int | Tensor],
        batch_size: int,
    ) -> Optional[Tensor]:
        use_condition = bool(getattr(self.generator, "use_class_conditioning", False) or getattr(self.planner, "use_class_conditioning", False))
        if not use_condition:
            return None

        if condition is None:
            raise ValueError("Condition labels required for class-conditioned sampling.")

        if isinstance(condition, int):
            cond_tensor = torch.full((batch_size,), condition, device=self.device, dtype=torch.long)
        elif torch.is_tensor(condition):
            cond_tensor = condition.to(device=self.device, dtype=torch.long)
        else:
            if isinstance(condition, Sequence) and not isinstance(condition, str):
                cond_tensor = torch.tensor(list(condition), device=self.device, dtype=torch.long)
            else:
                raise TypeError("Unsupported condition type.")

        cond_tensor = cond_tensor.view(-1)
        if cond_tensor.numel() == 1 and batch_size > 1:
            cond_tensor = cond_tensor.expand(batch_size)
        if cond_tensor.numel() != batch_size:
            raise ValueError("Number of condition labels must match batch size.")
        return cond_tensor

    def _canvas_to_images(self, canvas: Tensor) -> Tensor:
        return self.generator.unpatchify(canvas, self.patch_size, self.height, self.width)
