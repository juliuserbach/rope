"""
Utility to run a planner-guided generator for inference or iterative sampling.
"""

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from src.policy import PointerPlanner
from src.decoder_generator import ArbitraryOrderGenerator, DecoderKVCache, GeneratorKVCache
from src.visualization import build_attention_heatmaps


# We'll keep a minimal, explicit state as a plain dict to avoid dataclasses and
# to reduce memory duplication. State keys:
#   'history'        -> (B, L, dim_patch) generated patches in order
#   'history_latent' -> (B, L, dim_latent) cached decoder latents
#   'history_idx'    -> (B, L) indices of those patches in canonical spatial order
#   'mask'           -> (B, N_patches) bool mask (True = available/not generated)
#   'condition'      -> optional class labels tensor (B,)


def _unwrap_module(module: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module for common wrappers like DDP/DataParallel/torch.compile."""
    unwrapped = module
    while True:
        if isinstance(
            unwrapped,
            (torch.nn.parallel.DistributedDataParallel, torch.nn.parallel.DataParallel),
        ):
            unwrapped = unwrapped.module
            continue
        orig_mod = getattr(unwrapped, "_orig_mod", None)
        if isinstance(orig_mod, torch.nn.Module):
            unwrapped = orig_mod
            continue
        break
    return unwrapped



class CombinedGenerator(torch.nn.Module):
    """Wraps a planner and generator to provide high-level sampling helpers."""

    def __init__(self, planner: PointerPlanner, generator: ArbitraryOrderGenerator, vae: Optional[torch.nn.Module] = None):
        super().__init__()
        self.planner = _unwrap_module(planner)
        self.generator = _unwrap_module(generator)
        self.vae = vae
        self.num_patches = int(self.generator.N_patches)
        self.dim_patch = int(self.generator.dim_patch)
        self.dim_latent = int(self.generator.dim_latent)
        self.patch_size = int(self.generator.patch_size)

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

    def create_state(self, batch_size: int, condition: Optional[Sequence[int] | int | Tensor] = None) -> Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]:
        """Create an initial tuple state: (history, history_latent, history_idx, mask, condition).

        history: empty generated patches in generation order (B, L, dim_patch)
        history_latent: cached decoder latents aligned with history (B, L, dim_latent)
        history_idx: indices of those patches in canonical spatial order (B, L)
        mask: bool mask (B, N_patches) True = available/not generated
        condition: optional (B,) class labels tensor
        """
        cond_tensor = self._prepare_condition(condition, batch_size)

        history = torch.empty(batch_size, 0, self.dim_patch, device=self.device, dtype=self.dtype)
        history_latent = torch.empty(batch_size, 0, self.dim_latent, device=self.device, dtype=self.dtype)
        history_idx = torch.empty(batch_size, 0, dtype=torch.long, device=self.device)
        mask = torch.ones(batch_size, self.num_patches, dtype=torch.bool, device=self.device)

        return history, history_latent, history_idx, mask, cond_tensor

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        condition: Optional[Sequence[int] | int | Tensor] = None,
        *,
        greedy: bool = False,
        return_state: bool = False,
        record_steps: bool = False,
        log_attention: bool = False,
        initial_state: Optional[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]] = None,
    ) -> Tuple[
        Tensor,
        Optional[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]],
        Optional[List[Tuple[Tensor, Tensor, torch.distributions.Categorical]]],
        Optional[Dict[str, Dict[str, Any]]],
    ]:
        """Sample full images.

        steps (when recorded) are tuples of (indices, patch, distribution).
        Return value: (images, state_or_None, steps_or_None, attention_records_or_None).
        When `log_attention` is True the final element contains attention heatmaps for
        the planner and generator mirroring `render_policy_rollout`.
        """
        if initial_state is not None:
            state = initial_state
            inferred_batch = state[0].shape[0]
            if inferred_batch != batch_size:
                raise ValueError(
                    f"Initial state batch ({inferred_batch}) does not match requested batch_size ({batch_size})."
                )
            if condition is not None:
                cond_tensor = self._prepare_condition(condition, batch_size)
                state = (state[0], state[1], state[2], state[3], cond_tensor)
        else:
            state = self.create_state(batch_size, condition)

        # create kv caches so repeated decoding/planning reuses projections
        kv_cache_generator = self.generator.init_kv_cache()
        kv_cache_planner = (
            self.planner.init_kv_cache() if hasattr(self.planner, "init_kv_cache") else None
        )
        steps: List[Tuple[Tensor, Tensor, torch.distributions.Categorical]] = []
        attention_records: Optional[Dict[str, Dict[str, Any]]] = None
        generator_attn_ctx_first: Optional[Dict[str, Any]] = None
        policy_attn_ctx_first: Optional[Dict[str, Any]] = None
        generator_attn_ctx_last: Optional[Dict[str, Any]] = None
        policy_attn_ctx_last: Optional[Dict[str, Any]] = None
        generator_n_cond_tokens = 1 if (self.generator.use_class_conditioning and state[-1] is not None) else 0
        policy_n_cond_tokens = getattr(self.planner, "n_prefix_tokens", 0)
        if getattr(self.planner, "use_class_conditioning", False) and state[-1] is not None:
            cond_tokens = getattr(self.planner, "n_condition_tokens", 1)
            cond = state[-1]
            if torch.is_tensor(cond) and cond.dim() >= 2:
                if cond.dim() == 2 and cond.size(-1) == 2:
                    cond_tokens = 1
                elif cond.dim() == 3 and cond.size(-1) == 2:
                    valid = cond[..., 0] >= 0
                    if valid.numel() > 0:
                        cond_tokens = int(valid.sum(dim=1).max().item())
                    else:
                        cond_tokens = cond.shape[1]
                else:
                    cond_tokens = cond.shape[1]
            policy_n_cond_tokens += cond_tokens

        for _ in range(self.num_patches):
            _, _, _, mask, _ = state
            if not mask.any(dim=1).all():
                break
            state, step, attn_payload = self.generate_next(
                state,
                greedy=greedy,
                kv_cache_generator=kv_cache_generator,
                kv_cache_planner=kv_cache_planner,
                log_attention=log_attention,
            )
            if record_steps:
                steps.append(step)
            if log_attention and attn_payload:
                if "generator" in attn_payload:
                    if generator_attn_ctx_first is None:
                        generator_attn_ctx_first = attn_payload["generator"]
                    generator_attn_ctx_last = attn_payload["generator"]
                if "planner" in attn_payload:
                    if policy_attn_ctx_first is None:
                        policy_attn_ctx_first = attn_payload["planner"]
                    policy_attn_ctx_last = attn_payload["planner"]

        # Build canonical canvas from history lazily and unpatchify
        history, _, history_idx, _, _ = state
        canvas = self.get_canvas_from_history(history, history_idx)
        images = self.generator.unpatchify(canvas, self.patch_size, self.height, self.width)
        out_state = state if return_state else None
        out_steps = steps if record_steps else None
        if log_attention:
            combined_records: Dict[str, Dict[str, Any]] = {}
            last_records = self._build_attention_records(
                generator_ctx=generator_attn_ctx_last,
                policy_ctx=policy_attn_ctx_last,
                generator_n_cond_tokens=generator_n_cond_tokens,
                policy_n_cond_tokens=policy_n_cond_tokens,
            )
            if last_records:
                combined_records.update(last_records)
            first_records = self._build_attention_records(
                generator_ctx=generator_attn_ctx_first,
                policy_ctx=policy_attn_ctx_first,
                generator_n_cond_tokens=generator_n_cond_tokens,
                policy_n_cond_tokens=policy_n_cond_tokens,
                label="first",
            )
            if first_records:
                combined_records.update(first_records)
            attention_records = combined_records or None
        return images, out_state, out_steps, attention_records

    def generate_next(
        self,
        state: Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]],
        *,
        greedy: bool = False,
        kv_cache_generator: Optional[GeneratorKVCache] = None,
        kv_cache_planner: Optional[DecoderKVCache] = None,
        log_attention: bool = False,
    ) -> Tuple[
        Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]],
        Tuple[Tensor, Tensor, torch.distributions.Categorical],
        Optional[Dict[str, Dict[str, Any]]],
    ]:
        """Given a state tuple, predict the next patch and return (new_state, step).

        new_state is the updated (history, history_latent, history_idx, mask, condition).
        step is (indices, patch, distribution). When `log_attention` is True an optional
        attention payload describing planner/generator attention snapshots is returned.
        """
        history, history_latent, history_idx, mask, condition = state

        if history.shape[0] == 0:
            # empty batch is probably a user error
            raise ValueError("State appears empty; did you pass an unexpected tensor?")

        if not mask.any(dim=1).all():
            raise RuntimeError("No available patches left to generate.")

        candidate_mask = mask
        planner_snapshot = None
        planner_kwargs = dict(
            history=history,
            history_idx=history_idx,
            candidate_mask=candidate_mask,
            condition=condition,
            history_mask=None,
            cache=kv_cache_planner,
        )
        if log_attention:
            planner_kwargs["return_attn"] = True
        try:
            planner_out = self.planner(**planner_kwargs)
        except TypeError:
            planner_kwargs.pop("return_attn", None)
            planner_out = self.planner(**planner_kwargs)
        if log_attention and isinstance(planner_out, tuple) and len(planner_out) == 3:
            distribution, _, planner_snapshot = planner_out
        else:
            distribution, _ = planner_out  # type: ignore[misc]

        if greedy:
            indices = torch.argmax(distribution.probs, dim=-1, keepdim=True)
        else:
            sampled = distribution.sample()
            indices = sampled.unsqueeze(-1)

        generator_kwargs = dict(
            history=history_latent,
            history_idx=history_idx,
            query_idx=indices,
            condition=condition,
            cache=kv_cache_generator,
        )
        generator_attn_layers = None
        if log_attention:
            generator_kwargs["return_attn"] = True
        try:
            generator_out = self.generator.generate(**generator_kwargs)
        except TypeError:
            generator_kwargs.pop("return_attn", None)
            generator_out = self.generator.generate(**generator_kwargs)
        if log_attention and isinstance(generator_out, tuple) and len(generator_out) == 3:
            patches, patch_latent, generator_attn_layers = generator_out
        else:
            patches, patch_latent = generator_out  # type: ignore[misc]

        if patches.ndim != 3:
            raise RuntimeError("Generator returned unexpected patch shape.")

        # Append to history and history_idx
        new_history = torch.cat([history, patches], dim=1)
        new_history_latent = torch.cat([history_latent, patch_latent], dim=1)
        new_history_idx = torch.cat([history_idx, indices.long()], dim=1)

        # update mask: set selected indices to False
        batch_range = torch.arange(indices.shape[0], device=indices.device)
        flat_idx = indices.squeeze(-1)
        new_mask = mask.clone()
        new_mask[batch_range, flat_idx] = False

        new_state = (new_history, new_history_latent, new_history_idx, new_mask, condition)
        step = (indices, patches, distribution)
        attention_payload: Optional[Dict[str, Dict[str, Any]]] = None
        if log_attention and (planner_snapshot is not None or generator_attn_layers is not None):
            attention_payload = {}
            if generator_attn_layers is not None:
                attention_payload["generator"] = {
                    "attn_layers": generator_attn_layers,
                    "history_indices": history_idx.detach().clone(),
                    "query_indices": indices.detach().clone(),
                }
            if planner_snapshot is not None:
                query_positions = planner_snapshot.query_positions
                if query_positions is None:
                    # map chosen patch indices back to the planner query row that produced them
                    candidate_order = candidate_mask.long().cumsum(dim=1) - 1  # (B, N)
                    chosen_mask = candidate_mask.gather(1, indices)
                    query_positions = candidate_order.gather(1, indices)
                    query_positions = torch.where(chosen_mask, query_positions, torch.full_like(query_positions, -1))
                else:
                    query_positions = query_positions.unsqueeze(-1) if query_positions.ndim == 1 else query_positions

                attention_payload["planner"] = {
                    "attn_layers": planner_snapshot.attn_layers,
                    "history_indices": planner_snapshot.history_indices,
                    "actions": indices.squeeze(-1).detach().clone(),
                    "query_positions": query_positions.squeeze(-1).detach().clone(),
                }
        return new_state, step, attention_payload

    def get_canvas_from_history(self, history: Tensor, history_idx: Tensor) -> Tensor:
        """Scatter `history` (B, L, dim_patch) into canonical canvas (B, N_patches, dim_patch)."""
        return self.generator.scatter_to_canonical(history, history_idx)

    def get_image(self, state: Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]) -> Tensor:
        history, _, history_idx, _, _ = state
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
            cond_tensor = condition.to(device=self.device)
            if cond_tensor.dim() >= 2:
                if cond_tensor.size(0) != batch_size:
                    raise ValueError("Condition batch size must match batch size.")
                return cond_tensor
            cond_tensor = cond_tensor.to(dtype=torch.long)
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

    def _build_attention_records(
        self,
        *,
        generator_ctx: Optional[Dict[str, Any]],
        policy_ctx: Optional[Dict[str, Any]],
        generator_n_cond_tokens: int,
        policy_n_cond_tokens: int,
        label: Optional[str] = None,
    ) -> Optional[Dict[str, Dict[str, Any]]]:
        if generator_ctx is None and policy_ctx is None:
            return None

        records: Dict[str, Dict[str, Any]] = {}
        grid_side = self.grid_size
        key_suffix = f"_{label}" if label else ""
        title_suffix = f" ({label})" if label else ""

        if generator_ctx is not None:
            heatmaps = build_attention_heatmaps(
                generator_ctx["attn_layers"],
                generator_ctx["history_indices"],
                grid_side=grid_side,
                n_cond_tokens=generator_n_cond_tokens,
            )
            if heatmaps:
                records[f"generator{key_suffix}"] = {
                    "heatmaps": heatmaps,
                    "query_indices": generator_ctx["query_indices"].view(-1).cpu(),
                    "title_prefix": f"Generator query attention{title_suffix}",
                }

        if policy_ctx is not None:
            actions_cpu = policy_ctx["actions"].detach().cpu()
            query_positions = policy_ctx.get("query_positions")
            heatmaps = build_attention_heatmaps(
                policy_ctx["attn_layers"],
                policy_ctx["history_indices"],
                grid_side=grid_side,
                n_cond_tokens=policy_n_cond_tokens,
                query_positions=query_positions,
            )
            valid_mask = None
            if query_positions is not None:
                valid_mask = (query_positions.detach().cpu() >= 0)
            if heatmaps:
                records[f"policy{key_suffix}"] = {
                    "heatmaps": heatmaps,
                    "query_indices": actions_cpu,
                    "title_prefix": f"Policy query attention{title_suffix}",
                    "valid_mask": valid_mask,
                }

        return records or None
