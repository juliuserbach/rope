import time
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, Optional
from src.vae import AutoencoderKL

import torch
from torch.utils.data import DataLoader, Dataset
from src.utils import get_vae_scale_factor, prefill_sudoku_history
if TYPE_CHECKING:
    from src.decoder_generator import ArbitraryOrderGenerator


def _require_key(mapping: Any, key: str, path: str) -> Any:
    if mapping is None or key not in mapping:
        raise ValueError(f"Missing required key '{key}' in {path}.")
    return mapping[key]


def _require_mapping(mapping: Any, key: str, path: str) -> Any:
    value = _require_key(mapping, key, path)
    if value is None or not hasattr(value, "__contains__"):
        raise TypeError(f"{path}.{key} must be a mapping.")
    return value


def _has_non_prefix_history_mask(history_mask: Optional[torch.Tensor]) -> bool:
    if history_mask is None:
        return False
    mask_bool = history_mask.to(torch.bool)
    if mask_bool.ndim != 2 or mask_bool.shape[1] <= 1:
        return False
    return bool(((~mask_bool[:, :-1]) & mask_bool[:, 1:]).any().item())


def _has_non_uniform_history_lengths(history_mask: Optional[torch.Tensor]) -> bool:
    if history_mask is None:
        return False
    mask_bool = history_mask.to(torch.bool)
    if mask_bool.ndim != 2 or mask_bool.shape[0] <= 1:
        return False
    lengths = mask_bool.sum(dim=1)
    return not bool((lengths == lengths[0]).all().item())


def _rewind_decoder_kv_cache_one(cache: Optional[Any]) -> bool:
    if cache is None:
        return False
    cached_len = int(getattr(cache, "cached_len", 0))
    if cached_len <= 0:
        return True
    new_len = cached_len - 1
    layer_states = getattr(cache, "layer_states", None)
    if not isinstance(layer_states, list):
        return False
    for state in layer_states:
        if state is None:
            continue
        cached_kv = getattr(state, "cached_kv", None)
        if cached_kv is None:
            continue
        if not isinstance(cached_kv, tuple) or len(cached_kv) != 2:
            return False
        key, value = cached_kv
        if not torch.is_tensor(key) or not torch.is_tensor(value):
            return False
        if key.ndim < 2 or value.ndim < 2:
            return False
        if key.shape[-2] < cached_len or value.shape[-2] < cached_len:
            return False
        state.cached_kv = (
            key[..., :new_len, :],
            value[..., :new_len, :],
        )
    key_padding_mask = getattr(cache, "key_padding_mask", None)
    if torch.is_tensor(key_padding_mask):
        if key_padding_mask.shape[-1] < cached_len:
            return False
        cache.key_padding_mask = key_padding_mask[..., :new_len]
    last_hidden = getattr(cache, "last_hidden", None)
    if torch.is_tensor(last_hidden):
        if last_hidden.ndim >= 2 and last_hidden.shape[1] >= cached_len:
            cache.last_hidden = last_hidden[:, :new_len, ...]
        else:
            cache.last_hidden = None
    cache.cached_len = new_len
    return True


def _rewind_generator_kv_cache_one(cache: Optional[Any]) -> bool:
    if cache is None:
        return False
    has_subcaches = hasattr(cache, "history") or hasattr(cache, "decoder")
    if not has_subcaches:
        return _rewind_decoder_kv_cache_one(cache)
    ok = True
    history_cache = getattr(cache, "history", None)
    decoder_cache = getattr(cache, "decoder", None)
    if history_cache is not None:
        ok = _rewind_decoder_kv_cache_one(history_cache) and ok
    if decoder_cache is not None:
        ok = _rewind_decoder_kv_cache_one(decoder_cache) and ok
    return ok


def _add_timing(stats: Optional[Dict[str, float]], key: str, value: float) -> None:
    if stats is None:
        return
    stats[key] = float(stats.get(key, 0.0) + float(value))


def _timing_start(
    stats: Optional[Dict[str, float]], device: torch.device
) -> Optional[float]:
    if stats is None:
        return None
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)
    return time.perf_counter()


def _timing_end(
    stats: Optional[Dict[str, float]],
    key: str,
    start: Optional[float],
    device: torch.device,
) -> None:
    if stats is None or start is None:
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device=device)
    _add_timing(stats, key, time.perf_counter() - start)


def _ensure_finite_tensor(
    value: Optional[torch.Tensor],
    name: str,
    *,
    step: Optional[int] = None,
) -> None:
    if not torch.is_tensor(value):
        return
    finite = torch.isfinite(value)
    if bool(finite.all()):
        return
    bad = int((~finite).sum().item())
    total = int(value.numel())
    step_info = f" at step {step}" if step is not None else ""
    raise FloatingPointError(
        f"Environment encountered non-finite tensor '{name}'{step_info} "
        f"(bad={bad}/{total})."
    )


class Environment():
    """
    Reinforcement learning environment class for image generation.
    """
    def __init__(self, generator: "ArbitraryOrderGenerator", 
                 dataloader, 
                 vae: Optional[AutoencoderKL],
                 device, 
                 patch_size,
                 image_size,
                 online_encode,
                 config):
        self.generator = generator
        self.dataloader = dataloader
        self.device = device
        self.vae = vae
        self.online_encode = online_encode
        reward_cfg = _require_mapping(config, "reward", "env")
        self.teacher_forcing = bool(_require_key(config, "teacher_forcing", "env"))
        self.classifier_path = str(_require_key(config, "classifier_path", "env"))
        self.condition_mode = str(
            _require_key(config, "condition_mode", "env")
        ).lower().strip()
        if self.condition_mode not in {"labels", "givens_tokens", "none"}:
            raise ValueError(
                "env.condition_mode must be one of: labels, givens_tokens, none."
            )
        self.cfg_scale = float(_require_key(config, "cfg_scale", "env"))
        self.terminate_on_invalid = bool(_require_key(config, "terminate_on_invalid", "env"))
        givens_cfg = _require_mapping(config, "givens", "env")
        self.givens_mode = str(_require_key(givens_cfg, "mode", "env.givens")).lower().strip()
        if self.givens_mode not in {"random", "fixed"}:
            raise ValueError("env.givens.mode must be 'random' or 'fixed'.")
        self.givens_seed = int(_require_key(givens_cfg, "seed", "env.givens"))
        self.givens_history_order = str(
            _require_key(givens_cfg, "history_order", "env.givens")
        ).lower().strip()
        if self.givens_history_order not in {"random", "sorted", "canonical"}:
            raise ValueError(
                "env.givens.history_order must be 'random', 'sorted', or 'canonical'."
            )
        self.lpips_fn = None
        lpips_weight = float(_require_key(reward_cfg, "lpips_weight", "env.reward"))
        if bool(_require_key(config, "use_lpips", "env")) or lpips_weight > 0.0:
            import lpips

            self.lpips_fn = lpips.LPIPS(net="alex").to(device)
        # prepare dataloader iterator
        self.data_iter = iter(self.dataloader)
        self.config = config
        prefill_mode = str(_require_key(config, "prefill", "env")).lower().strip()
        if prefill_mode not in {"none", "sudoku"}:
            raise ValueError(f"Unsupported prefill mode '{prefill_mode}'.")
        self.prefill_mode = prefill_mode
        self.sudoku_mode = prefill_mode == "sudoku"
        # sequence length for each episode (n patches to generate)
        # N_patches = H * W / patch_size**2
        self.image_size = image_size
        self.seq_len = (image_size // patch_size) ** 2
        self.group_size = 1
        self.base_batch_size = None
        self.diffusion_reward = bool(
            _require_key(reward_cfg, "diffusion_reward", "env.reward")
        )
        self.diffusion_reward_scale = float(
            _require_key(reward_cfg, "diffusion_reward_scale", "env.reward")
        )
        self.diffusion_reward_batch_chunk = int(
            _require_key(reward_cfg, "diffusion_reward_batch_chunk", "env.reward")
        )
        if self.diffusion_reward_batch_chunk < 0:
            raise ValueError("env.reward.diffusion_reward_batch_chunk must be >= 0.")
        self.diffusion_reward_mode = str(
            _require_key(reward_cfg, "diffusion_reward_mode", "env.reward")
        ).lower()
        self.log_prob_reward = bool(_require_key(reward_cfg, "log_prob_reward", "env.reward"))
        self.log_prob_reward_scale = float(
            _require_key(reward_cfg, "log_prob_reward_scale", "env.reward")
        )
        self.log_prob_reward_mode = str(
            _require_key(reward_cfg, "log_prob_reward_mode", "env.reward")
        ).lower()
        self.log_prob_reward_jacfwd = bool(
            _require_key(reward_cfg, "log_prob_reward_jacfwd", "env.reward")
        )
        self.log_prob_reward_num_samples = int(
            _require_key(reward_cfg, "log_prob_reward_num_samples", "env.reward")
        )
        if self.log_prob_reward_num_samples < 1:
            raise ValueError("log_prob_reward_num_samples must be >= 1.")
        self.log_prob_reward_noise_by_index = bool(
            _require_key(reward_cfg, "log_prob_reward_noise_by_index", "env.reward")
        )
        self.log_prob_reward_compile = bool(
            _require_key(reward_cfg, "log_prob_reward_compile", "env.reward")
        )
        log_prob_precision = str(
            _require_key(reward_cfg, "log_prob_reward_precision", "env.reward")
        ).lower()
        if log_prob_precision not in {"fp32", "match"}:
            raise ValueError(
                "log_prob_reward_precision must be 'fp32' or 'match'."
            )
        self.log_prob_reward_precision = log_prob_precision
        self.log_prob_reward_target = str(
            _require_key(reward_cfg, "log_prob_reward_target", "env.reward")
        ).lower()
        if self.log_prob_reward_target not in {"sample", "ground_truth"}:
            raise ValueError(
                "log_prob_reward_target must be 'sample' or 'ground_truth'."
            )
        self.divergence_method = str(
            _require_key(reward_cfg, "divergence_method", "env.reward")
        ).lower()
        self.hutchinson_noise_type = str(
            _require_key(reward_cfg, "hutchinson_noise_type", "env.reward")
        ).lower()
        self.hutchinson_samples = int(
            _require_key(reward_cfg, "hutchinson_samples", "env.reward")
        )
        self.solution_set_enabled = bool(_require_key(reward_cfg, "solution_set", "env.reward"))
        self.solution_set_max = int(_require_key(reward_cfg, "solution_set_max", "env.reward"))
        self.accuracy_reward_weight = float(_require_key(reward_cfg, "accuracy", "env.reward"))
        self.positive_accuracy_reward = float(
            _require_key(reward_cfg, "positive_accuracy_reward", "env.reward")
        )
        self.digit_accuracy_weight = float(_require_key(reward_cfg, "digit_accuracy", "env.reward"))
        self.positive_digit_accuracy_reward = float(
            _require_key(reward_cfg, "positive_digit_accuracy_reward", "env.reward")
        )
        self.negative_accuracy_penalty = float(
            _require_key(reward_cfg, "negative_accuracy_penalty", "env.reward")
        )
        validity_mode = str(
            _require_key(reward_cfg, "validity_mode", "env.reward")
        ).lower().strip()
        if validity_mode not in {"solvable", "local"}:
            raise ValueError("reward.validity_mode must be 'solvable' or 'local'.")
        self.validity_mode = validity_mode
        self.generator_trainable = any(p.requires_grad for p in self.generator.parameters())
        # Optional optimization: run expensive model path only on still-active rows.
        # Disabled by default because compacted substeps can change numerics.
        self.compact_active_substep = bool(config.get("compact_active_substep", False))
        self._fixed_givens_permutation = None
        self._fixed_givens_seed = None
        if self.log_prob_reward and self.log_prob_reward_mode != "per_step":
            raise ValueError("log_prob_reward_mode only supports 'per_step' right now.")
    
    def compute_validity_diagnostics(self, accumulated_log_probs: torch.Tensor, valid_bool: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        """
        Compute diagnostic information about the correlation between log_prob and validity.
        Returns raw tensors for aggregation across batch; caller is responsible for logging.

        Args:
            accumulated_log_probs: (B,) tensor of accumulated log probabilities per episode
            valid_bool: (B,) tensor indicating which episodes resulted in valid Sudokus

        Returns:
            Dictionary with diagnostic tensors, or None if no data available
        """
        if not self.log_prob_reward:
            return None

        with torch.no_grad():
            valid_mask = valid_bool.to(torch.bool)

            if valid_mask.numel() == 0:
                return None

            diagnostics = {
                'log_probs_all': accumulated_log_probs.detach().clone(),
                'valid_mask': valid_mask.detach().clone(),
            }
            return diagnostics

    def reset(self, given_ratio: float , group_size: int = 1):
        # given_ratio may be a scalar or per-sample tensor; values are clipped to [0, 1].
        try:
            sample = next(self.data_iter)
        except StopIteration:
            self.data_iter = iter(self.dataloader)
            sample = next(self.data_iter)

        gt, condition = sample
        device = self.device
        base_batch_size = gt.shape[0]
        self.group_size = int(group_size)
        self.base_batch_size = int(base_batch_size)

        if group_size > 1:
            gt = gt.repeat_interleave(group_size, dim=0)
            if condition is not None and hasattr(condition, "repeat_interleave"):
                condition = condition.repeat_interleave(group_size, dim=0)
        # align per-sample given ratios with batch after group replication
        if torch.is_tensor(given_ratio):
            given_ratio_tensor = given_ratio.to(device=device, dtype=torch.float32).view(-1)
        else:
            given_ratio_tensor = torch.tensor([given_ratio], device=device, dtype=torch.float32)

        gt = gt.to(device, non_blocking=True)
        if condition is not None and hasattr(condition, "to"):
            condition = condition.to(device=device, dtype=torch.long, non_blocking=True)
        gt_digits = None
        label_condition = None
        if torch.is_tensor(condition) and condition.dim() >= 2:
            gt_digits = condition
            if getattr(self.generator, "use_class_conditioning", False):
                raise ValueError(
                    "Digit grids provided via condition, but class conditioning is enabled."
                )
        elif torch.is_tensor(condition) and condition.dim() <= 1:
            label_condition = condition

        batch_size = gt.shape[0]
        if (
            group_size > 1
            and given_ratio_tensor.numel() == base_batch_size
            and batch_size == base_batch_size * group_size
        ):
            given_ratio_tensor = given_ratio_tensor.repeat_interleave(group_size)
        if given_ratio_tensor.numel() == 1 and batch_size > 1:
            given_ratio_tensor = given_ratio_tensor.expand(batch_size)
        elif given_ratio_tensor.numel() != batch_size:
            raise ValueError(
                f"given_ratio must be a scalar or per-sample tensor of size "
                f"{batch_size} (or base size {base_batch_size} when group_size>1)."
            )
        given_ratio_tensor = given_ratio_tensor.clamp(0.0, 1.0)
        self.given_ratio = given_ratio_tensor
        digit_accuracy_weight = self.digit_accuracy_weight
        positive_digit_accuracy_reward = self.positive_digit_accuracy_reward
        if (digit_accuracy_weight > 0.0 or positive_digit_accuracy_reward > 0.0) and gt_digits is None:
            raise ValueError(
                "Digit accuracy reward enabled but ground-truth digits were not provided."
            )
        

        if self.vae is not None and self.online_encode:
            # encode ground-truth images to latent space
            with torch.no_grad():
                gt = self.vae.encode(gt).sample() * get_vae_scale_factor(self.vae, default=1.0)
            
        gt_patches = self.generator.patchify(
            gt,
            self.generator.patch_size,
        )  # B, N_patches, dim_patch
        log_prob_noise_by_index = None
        if (
            self.log_prob_reward
            and self.log_prob_reward_target == "sample"
            and self.log_prob_reward_noise_by_index
        ):
            noise_shape = (
                self.log_prob_reward_num_samples,
                base_batch_size,
                self.seq_len,
                self.generator.dim_patch,
            )
            base_noise = torch.randn(
                noise_shape,
                device=device,
                dtype=gt_patches.dtype,
            )
            if group_size > 1:
                log_prob_noise_by_index = base_noise.repeat_interleave(group_size, dim=1)
            else:
                log_prob_noise_by_index = base_noise
            # log_prob_noise_by_index = log_prob_noise_by_index.repeat_interleave(self.seq_len, dim=2)

        if self.sudoku_mode:
            num_given = (self.seq_len * given_ratio_tensor).to(torch.long)
            permutation = None
            givens_mode = self.givens_mode
            givens_seed = self.givens_seed
            givens_history_order = self.givens_history_order

            if givens_mode == "fixed":
                needs_init = (
                    self._fixed_givens_permutation is None
                    or self._fixed_givens_seed != givens_seed
                    or (
                        torch.is_tensor(self._fixed_givens_permutation)
                        and self._fixed_givens_permutation.shape[-1] != self.seq_len
                    )
                )
                if needs_init:
                    gen = torch.Generator(device=device)
                    gen.manual_seed(givens_seed)
                    self._fixed_givens_permutation = torch.argsort(
                        torch.rand(1, self.seq_len, device=device, generator=gen), dim=-1
                    )
                    self._fixed_givens_seed = givens_seed
                base_perm = self._fixed_givens_permutation
                if base_perm.device != device:
                    base_perm = base_perm.to(device)
                base_perm = base_perm.expand(base_batch_size, -1)
                permutation = (
                    base_perm.repeat_interleave(group_size, dim=0)
                    if group_size > 1
                    else base_perm
                )
            elif group_size > 1:
                base_perm = torch.argsort(
                    torch.rand(base_batch_size, self.seq_len, device=device), dim=-1
                )
                permutation = base_perm.repeat_interleave(group_size, dim=0)
            history, history_idx, history_mask, mask = prefill_sudoku_history(
                patch_tokens=gt_patches,
                num_given=num_given,
                img_size=self.image_size,
                patch_size=self.generator.patch_size,
                device=device,
                permutation=permutation,
                require_uniform=False,
            )
            if (
                givens_history_order in {"sorted", "canonical"}
                and history_idx.numel() > 0
                and history.shape[1] > 0
            ):
                # Sort the prefilled givens by cell index (history_idx) to reduce order noise.
                # Keep padded entries at the end by assigning them a large sort key.
                num_patches = int(self.seq_len)
                pad_key = num_patches + 1
                sort_key = torch.where(
                    history_mask.to(torch.bool),
                    history_idx,
                    torch.full_like(history_idx, pad_key),
                )
                order = torch.argsort(sort_key, dim=1)
                history_idx = torch.gather(history_idx, 1, order)
                history_mask = torch.gather(history_mask, 1, order)
                order_expanded = order.unsqueeze(-1).expand(-1, -1, history.shape[-1])
                history = torch.gather(history, 1, order_expanded)
        else:
            history = gt_patches.new_empty((batch_size, 0, gt_patches.shape[-1]))
            history_idx = torch.empty((batch_size, 0), device=device, dtype=torch.long)
            history_mask = torch.empty((batch_size, 0), device=device, dtype=torch.bool)
            mask = torch.ones((batch_size, self.seq_len), device=device, dtype=torch.bool)
        history_latent = self.generator.to_latent(history)
        given_mask = mask.logical_not()
        condition_mode = self.condition_mode
        if condition_mode == "labels":
            condition = label_condition
        elif condition_mode in {"givens_tokens", "none"}:
            # Givens are already part of the prefilled history/context.
            condition = None
        else:
            raise ValueError(
                f"Unsupported condition_mode '{condition_mode}'. "
                "Expected one of: labels, givens_tokens, none."
            )

        solution_set = None
        solution_mask = None
        if self.solution_set_enabled:
            if gt_digits is None:
                raise ValueError(
                    "Solution-set validation enabled but ground-truth digits were not provided."
                )
            if int(self.generator.patch_size) != 1:
                raise ValueError("Solution-set validation requires patch_size=1.")
            grid_side = int(self.image_size // self.generator.patch_size)
            if grid_side * grid_side != int(self.seq_len):
                raise ValueError("Sudoku grid size mismatch for solution-set validation.")
            given_mask_grid = given_mask.view(batch_size, grid_side, grid_side)
            if group_size > 1:
                given_mask_base = given_mask_grid.view(
                    base_batch_size, group_size, grid_side, grid_side
                )[:, 0]
                gt_digits_base = gt_digits.view(
                    base_batch_size, group_size, grid_side, grid_side
                )[:, 0]
            else:
                given_mask_base = given_mask_grid
                gt_digits_base = gt_digits

            puzzle_base = torch.where(
                given_mask_base, gt_digits_base, torch.zeros_like(gt_digits_base)
            )
            from src.mnist_sudoku_evaluation import enumerate_sudoku_solutions

            solutions_list = []
            solution_mask_list = []
            for b in range(puzzle_base.shape[0]):
                sols, _ = enumerate_sudoku_solutions(
                    puzzle_base[b], limit=self.solution_set_max
                )
                if not sols:
                    raise ValueError("No solutions found for givens mask.")
                sol_tensor = torch.tensor(sols, dtype=torch.long)
                num_solutions = sol_tensor.shape[0]
                if num_solutions < self.solution_set_max:
                    pad = torch.full(
                        (self.solution_set_max - num_solutions, sol_tensor.shape[1]),
                        -1,
                        dtype=sol_tensor.dtype,
                    )
                    sol_tensor = torch.cat([sol_tensor, pad], dim=0)
                sol_tensor = sol_tensor.view(self.solution_set_max, grid_side, grid_side)
                solutions_list.append(sol_tensor)
                mask_row = torch.zeros(self.solution_set_max, dtype=torch.bool)
                mask_row[:num_solutions] = True
                solution_mask_list.append(mask_row)
            solution_set = torch.stack(solutions_list).to(device=device)
            solution_mask = torch.stack(solution_mask_list).to(device=device)
            if group_size > 1:
                solution_set = solution_set.repeat_interleave(group_size, dim=0)
                solution_mask = solution_mask.repeat_interleave(group_size, dim=0)

        # init kv-cache
        kv_cache = self.generator.init_kv_cache()
        valid = torch.ones(batch_size, device=device)
        done_mask = torch.zeros(batch_size, device=device, dtype=torch.bool)
        # track accumulated log probs for diagnostics
        accumulated_log_probs = torch.zeros(batch_size, device=device)
        # Track the latest log-prob assigned to each patch index. This is used to
        # make revisit rewards overwrite prior values instead of double-counting.
        log_prob_per_patch = torch.zeros(
            batch_size,
            gt_patches.shape[1],
            device=device,
            dtype=torch.float32,
        )

        self.mask = mask
        state = {
            'mask': mask,
            'gt_image': gt,
            'gt': gt,
            'gt_patches': gt_patches,
            'condition': condition,
            'gt_digits': gt_digits,
            'given_mask': given_mask,
            'history': history,
            'history_latent': history_latent,
            'history_idx': history_idx,
            'history_mask': history_mask,
            'kv_cache': kv_cache,
            'solution_set': solution_set,
            'solution_mask': solution_mask,
            'valid': valid,
            'done_mask': done_mask,
            'accumulated_log_probs': accumulated_log_probs,
            'log_prob_per_patch': log_prob_per_patch,
            'log_prob_noise_by_index': log_prob_noise_by_index,
            'policy_cache_needs_reset': False,
            'policy_cache_rewind_one': False,
            'final_l1': None,
        }
        return state


    def step(
        self,
        state,
        action,
        t,
        *,
        fast_rollout: bool = False,
        timing: Optional[Dict[str, float]] = None,
    ):
        """
        Take a step in the environment by applying the action (which patch to generate)
        at time step t to the canvas.
        """
        # action is the patch index to generate
        # mask saves which patches are still to be generated (1 = not generated, 0 = generated)
        # history are the patches generated so far (in latent space)
        # history_idx are the indices of the generated patches
        mask = state['mask']
        step_timer = _timing_start(timing, mask.device)
        history_latent = state['history_latent']
        history = state['history']
        history_idx = state['history_idx']
        history_mask = state.get('history_mask')
        condition = state['condition']
        gt_digits = state.get('gt_digits')
        given_mask = state.get('given_mask')
        kv_cache = state.get('kv_cache', None)
        active_kv_cache = kv_cache
        if fast_rollout:
            # Fast rollout does not call the generator decoder, so skip cache checks.
            active_kv_cache = None
        elif active_kv_cache is not None:
            if _has_non_prefix_history_mask(history_mask):
                active_kv_cache = None
            elif _has_non_uniform_history_lengths(history_mask):
                # Decoder cache expects a globally consistent prefix length progression.
                # With mixed per-sample givens, cached and non-cached generation diverge.
                active_kv_cache = None
        solution_set = state.get('solution_set')
        solution_mask = state.get('solution_mask')
        prev_valid = state.get('valid', torch.ones(mask.shape[0], device=mask.device)).to(torch.bool)
        done_mask = state.get('done_mask')
        if done_mask is None:
            done_mask = torch.zeros(mask.shape[0], device=mask.device, dtype=torch.bool)
        active_mask = ~done_mask
        accumulated_log_probs = state.get('accumulated_log_probs', torch.zeros(mask.shape[0], device=mask.device))
        log_prob_per_patch = state.get(
            "log_prob_per_patch",
            torch.zeros(mask.shape[0], mask.shape[1], device=mask.device, dtype=torch.float32),
        )
        log_prob_noise_by_index = state.get('log_prob_noise_by_index')
        final_l1 = state.get('final_l1')
        sudoku_mode = self.sudoku_mode

        if action.dim() == 1:
            query_idx = action.unsqueeze(1)
        else:
            query_idx = action
        query_idx = query_idx.long()
        safe_query_idx = torch.where(
            active_mask.unsqueeze(1),
            query_idx,
            torch.zeros_like(query_idx),
        )

        batch_size = mask.shape[0]
        batch_indices = torch.arange(batch_size, device=mask.device)
        query_len = safe_query_idx.shape[1]
        flat_query_idx = safe_query_idx[:, 0]
        target_patches = state['gt_patches']
        target_patch = torch.gather(
            target_patches,
            dim=1,
            index=safe_query_idx.unsqueeze(-1).expand(-1, -1, target_patches.shape[-1]),
        )

        if fast_rollout:
            fast_rollout_timer = _timing_start(timing, mask.device)
            # Fast teacher-forced rollout: skip generator/log-prob/reward computation.
            flat_query_idx = flat_query_idx.to(device=mask.device)
            update_idx = safe_query_idx
            current_vals = mask.gather(1, update_idx)
            updated_vals = torch.where(
                active_mask.unsqueeze(1),
                torch.zeros_like(current_vals),
                current_vals,
            )
            mask.scatter_(1, update_idx, updated_vals)

            new_patch = target_patch
            target_latent_patch = self.generator.to_latent(new_patch)
            active_patch_mask = active_mask.view(batch_size, 1, 1)
            new_patch = torch.where(
                active_patch_mask, new_patch, torch.zeros_like(new_patch)
            )
            target_latent_patch = torch.where(
                active_patch_mask,
                target_latent_patch,
                torch.zeros_like(target_latent_patch),
            )
            if new_patch.dtype != history.dtype:
                new_patch = new_patch.to(dtype=history.dtype)
            if target_latent_patch.dtype != history_latent.dtype:
                target_latent_patch = target_latent_patch.to(
                    dtype=history_latent.dtype
                )
            if history_mask is None:
                history_mask = torch.ones(
                    history_idx.shape[0],
                    history_idx.shape[1],
                    device=history_idx.device,
                    dtype=torch.bool,
                )
            overwrite_happened = False
            only_revisit = False
            if query_len == 1:
                valid_counts = history_mask.sum(dim=1).to(dtype=torch.long)
                has_history = valid_counts > 0
                last_pos = (valid_counts - 1).clamp(min=0)
                if history_idx.shape[1] > 0:
                    last_idx_raw = history_idx[batch_indices, last_pos]
                else:
                    last_idx_raw = torch.full_like(flat_query_idx, -1)
                last_idx = torch.where(
                    has_history,
                    last_idx_raw,
                    torch.full_like(flat_query_idx, -1),
                )
                revisit_rows = (
                    active_mask
                    & (current_vals.squeeze(1) == 0)
                    & has_history
                    & (flat_query_idx == last_idx)
                )
                overwrite_happened = bool(revisit_rows.any().item())
                non_revisit_rows = active_mask & (~revisit_rows)
                only_revisit = overwrite_happened and (not bool(non_revisit_rows.any().item()))

                write_pos = valid_counts.clone()
                write_pos[revisit_rows] = last_pos[revisit_rows]
                need_extend = non_revisit_rows & (write_pos >= history.shape[1])
                if bool(need_extend.any()):
                    history_pad = history.new_zeros(history.shape[0], 1, history.shape[-1])
                    history_latent_pad = history_latent.new_zeros(
                        history_latent.shape[0], 1, history_latent.shape[-1]
                    )
                    history_idx_pad = history_idx.new_full((history_idx.shape[0], 1), -1)
                    history_mask_pad = history_mask.new_zeros(history_mask.shape[0], 1)
                    history = torch.cat(
                        [history, history_pad],
                        dim=1,
                    )
                    history_latent = torch.cat(
                        [history_latent, history_latent_pad],
                        dim=1,
                    )
                    history_idx = torch.cat(
                        [history_idx, history_idx_pad],
                        dim=1,
                    )
                    history_mask = torch.cat(
                        [history_mask, history_mask_pad],
                        dim=1,
                    )

                active_rows = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
                if active_rows.numel() > 0:
                    write_pos_active = write_pos[active_rows]
                    history[active_rows, write_pos_active] = new_patch.squeeze(1)[active_rows]
                    history_latent[active_rows, write_pos_active] = target_latent_patch.squeeze(1)[active_rows]
                    history_idx[active_rows, write_pos_active] = flat_query_idx[active_rows]
                    history_mask[active_rows, write_pos_active] = True
            else:
                history = torch.cat([history, new_patch], dim=1)
                history_latent = torch.cat([history_latent, target_latent_patch], dim=1)
                appended_idx = torch.where(
                    active_mask.view(batch_size, 1),
                    safe_query_idx,
                    torch.full_like(safe_query_idx, -1),
                )
                history_idx = torch.cat([history_idx, appended_idx], dim=1)
                history_mask = torch.cat(
                    [history_mask, active_mask.view(batch_size, 1).expand(-1, query_len)], dim=1
                )

            cache_rewind_one = overwrite_happened and only_revisit
            cache_reset_needed = overwrite_happened and (not cache_rewind_one)
            next_kv_cache = active_kv_cache
            if cache_rewind_one:
                rewound = _rewind_generator_kv_cache_one(active_kv_cache)
                if not rewound:
                    cache_reset_needed = True
            if cache_reset_needed:
                next_kv_cache = self.generator.init_kv_cache()

            done_by_horizon = mask.sum(dim=1) == 0
            done_mask = torch.logical_or(done_mask, done_by_horizon)
            valid_bool = prev_valid
            reward = torch.zeros(
                batch_size, device=mask.device, dtype=target_patch.dtype
            )
            done = bool(done_mask.all() or t == self.seq_len - 1)
            next_state = {
                'history': history,
                'history_latent': history_latent,
                'history_idx': history_idx,
                'history_mask': history_mask,
                'mask': mask,
                'gt_image': state['gt_image'],
                'gt': state['gt_image'],
                'gt_patches': state['gt_patches'],
                'condition': condition,
                'gt_digits': gt_digits,
                'given_mask': given_mask,
                'kv_cache': next_kv_cache,
                'solution_set': solution_set,
                'solution_mask': solution_mask,
                'valid': valid_bool,
                'done_mask': done_mask,
                'accumulated_log_probs': accumulated_log_probs,
                'log_prob_per_patch': log_prob_per_patch,
                'log_prob_noise_by_index': log_prob_noise_by_index,
                'policy_cache_needs_reset': cache_reset_needed,
                'policy_cache_rewind_one': cache_rewind_one,
                'log_prob_sample_var': None,
                'log_prob_mean_var': None,
                'final_l1': final_l1,
            }
            self.mask = mask
            _timing_end(timing, "env/fast_rollout_step", fast_rollout_timer, mask.device)
            _timing_end(timing, "env/step_total", step_timer, mask.device)
            return next_state, reward, done, None

        # When some samples have already terminated, run the expensive model path
        # only on active rows and merge back to the full batch.
        if self.compact_active_substep and active_mask.any() and not bool(active_mask.all()):
            compact_active_timer = _timing_start(timing, mask.device)
            active_indices = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            active_action = (
                action[active_indices]
                if action.dim() == 1
                else action[active_indices, ...]
            )

            def _slice_batch_tensor(value: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
                if value is None:
                    return None
                return value[active_indices]

            compact_state = {
                "mask": mask[active_indices],
                "gt_image": state["gt_image"][active_indices],
                "gt": state["gt"][active_indices],
                "gt_patches": state["gt_patches"][active_indices],
                "condition": _slice_batch_tensor(condition),
                "gt_digits": _slice_batch_tensor(gt_digits),
                "given_mask": _slice_batch_tensor(given_mask),
                "history": history[active_indices],
                "history_latent": history_latent[active_indices],
                "history_idx": history_idx[active_indices],
                "history_mask": _slice_batch_tensor(history_mask),
                # Cache tensors are batch-shaped; disable cache in compacted mode.
                "kv_cache": None,
                "solution_set": _slice_batch_tensor(solution_set),
                "solution_mask": _slice_batch_tensor(solution_mask),
                "valid": prev_valid[active_indices].to(mask.dtype),
                "done_mask": torch.zeros_like(done_mask[active_indices]),
                "accumulated_log_probs": accumulated_log_probs[active_indices],
                "log_prob_per_patch": log_prob_per_patch[active_indices],
                "policy_cache_needs_reset": bool(state.get("policy_cache_needs_reset", False)),
                "policy_cache_rewind_one": bool(state.get("policy_cache_rewind_one", False)),
                "log_prob_noise_by_index": (
                    log_prob_noise_by_index[:, active_indices]
                    if torch.is_tensor(log_prob_noise_by_index)
                    else None
                ),
                "final_l1": (
                    final_l1[active_indices] if torch.is_tensor(final_l1) else final_l1
                ),
            }
            compact_next_state, compact_reward, _, compact_diffusion = self.step(
                compact_state,
                active_action,
                t,
                fast_rollout=False,
                timing=None,
            )
            _timing_end(
                timing, "env/compact_active_substep", compact_active_timer, mask.device
            )

            # Rebuild full-batch tensors with a padded no-op transition for rows that
            # were already done before this step.
            compact_merge_timer = _timing_start(timing, mask.device)
            step_growth = compact_next_state["history"].shape[1] - history[active_indices].shape[1]
            if step_growth < 0:
                raise ValueError("Compact step produced a shorter history, which is invalid.")
            history_pad = torch.zeros(
                batch_size, step_growth, history.shape[-1], device=history.device, dtype=history.dtype
            )
            history_latent_pad = torch.zeros(
                batch_size,
                step_growth,
                history_latent.shape[-1],
                device=history_latent.device,
                dtype=history_latent.dtype,
            )
            history_idx_pad = torch.full(
                (batch_size, step_growth),
                -1,
                device=history_idx.device,
                dtype=history_idx.dtype,
            )
            if history_mask is None:
                base_history_mask = torch.ones_like(history_idx, dtype=torch.bool)
            else:
                base_history_mask = history_mask.to(dtype=torch.bool)
            history_mask_pad = torch.zeros(
                batch_size, step_growth, device=base_history_mask.device, dtype=torch.bool
            )

            merged_history = torch.cat([history, history_pad], dim=1)
            merged_history_latent = torch.cat([history_latent, history_latent_pad], dim=1)
            merged_history_idx = torch.cat([history_idx, history_idx_pad], dim=1)
            merged_history_mask = torch.cat([base_history_mask, history_mask_pad], dim=1)
            merged_history[active_indices] = compact_next_state["history"]
            merged_history_latent[active_indices] = compact_next_state["history_latent"]
            merged_history_idx[active_indices] = compact_next_state["history_idx"]
            merged_history_mask[active_indices] = compact_next_state["history_mask"].to(
                dtype=torch.bool
            )

            merged_mask = mask.clone()
            merged_mask[active_indices] = compact_next_state["mask"]

            merged_valid = prev_valid.clone()
            merged_valid[active_indices] = compact_next_state["valid"].to(torch.bool)

            merged_done_mask = done_mask.clone()
            merged_done_mask[active_indices] = compact_next_state["done_mask"].to(torch.bool)

            merged_accum_log_probs = accumulated_log_probs.clone()
            merged_accum_log_probs[active_indices] = compact_next_state[
                "accumulated_log_probs"
            ]
            merged_log_prob_per_patch = log_prob_per_patch.clone()
            merged_log_prob_per_patch[active_indices] = compact_next_state[
                "log_prob_per_patch"
            ]

            merged_solution_mask = solution_mask
            compact_solution_mask = compact_next_state.get("solution_mask")
            if (
                torch.is_tensor(solution_mask)
                and torch.is_tensor(compact_solution_mask)
                and solution_mask.shape[1:] == compact_solution_mask.shape[1:]
            ):
                merged_solution_mask = solution_mask.clone()
                merged_solution_mask[active_indices] = compact_solution_mask

            merged_final_l1 = final_l1
            compact_final_l1 = compact_next_state.get("final_l1")
            if torch.is_tensor(compact_final_l1):
                if (
                    torch.is_tensor(final_l1)
                    and final_l1.shape[0] == batch_size
                ):
                    merged_final_l1 = final_l1.clone()
                else:
                    merged_final_l1 = torch.zeros(
                        batch_size,
                        device=compact_final_l1.device,
                        dtype=compact_final_l1.dtype,
                    )
                merged_final_l1[active_indices] = compact_final_l1
            elif compact_final_l1 is not None and not torch.is_tensor(final_l1):
                merged_final_l1 = compact_final_l1

            reward = torch.zeros(
                batch_size,
                device=compact_reward.device,
                dtype=compact_reward.dtype,
            )
            reward[active_indices] = compact_reward

            merged_sample_var = None
            compact_sample_var = compact_next_state.get("log_prob_sample_var")
            if compact_sample_var is not None:
                merged_sample_var = torch.zeros(
                    batch_size,
                    device=compact_sample_var.device,
                    dtype=compact_sample_var.dtype,
                )
                merged_sample_var[active_indices] = compact_sample_var

            merged_mean_var = None
            compact_mean_var = compact_next_state.get("log_prob_mean_var")
            if compact_mean_var is not None:
                merged_mean_var = torch.zeros(
                    batch_size,
                    device=compact_mean_var.device,
                    dtype=compact_mean_var.dtype,
                )
                merged_mean_var[active_indices] = compact_mean_var

            diffusion_loss = None
            if torch.is_tensor(compact_diffusion):
                diffusion_loss = torch.zeros(
                    batch_size,
                    device=compact_diffusion.device,
                    dtype=compact_diffusion.dtype,
                )
                diffusion_loss[active_indices] = compact_diffusion

            done = bool(merged_done_mask.all() or t == self.seq_len - 1)
            next_state = {
                "history": merged_history,
                "history_latent": merged_history_latent,
                "history_idx": merged_history_idx,
                "history_mask": merged_history_mask,
                "mask": merged_mask,
                "gt_image": state["gt_image"],
                "gt": state["gt_image"],
                "gt_patches": state["gt_patches"],
                "condition": condition,
                "gt_digits": gt_digits,
                "given_mask": given_mask,
                "kv_cache": None,
                "solution_set": solution_set,
                "solution_mask": merged_solution_mask,
                "valid": merged_valid,
                "done_mask": merged_done_mask,
                "accumulated_log_probs": merged_accum_log_probs,
                "log_prob_per_patch": merged_log_prob_per_patch,
                "log_prob_noise_by_index": log_prob_noise_by_index,
                "policy_cache_needs_reset": bool(
                    compact_next_state.get("policy_cache_needs_reset", False)
                ),
                "policy_cache_rewind_one": bool(
                    compact_next_state.get("policy_cache_rewind_one", False)
                ),
                "log_prob_sample_var": merged_sample_var,
                "log_prob_mean_var": merged_mean_var,
                "final_l1": merged_final_l1,
            }
            self.mask = merged_mask
            _timing_end(timing, "env/compact_merge", compact_merge_timer, mask.device)
            _timing_end(timing, "env/step_total", step_timer, mask.device)
            return next_state, reward, done, diffusion_loss

        # reward-mode flags (computed early to decide if we need a sampled patch)
        accuracy_reward_weight = self.accuracy_reward_weight
        positive_accuracy_reward = self.positive_accuracy_reward
        digit_accuracy_weight = self.digit_accuracy_weight
        positive_digit_accuracy_reward = self.positive_digit_accuracy_reward
        solution_set_mode = bool(self.solution_set_enabled and solution_set is not None)
        digit_mode = (digit_accuracy_weight > 0.0) or (positive_digit_accuracy_reward > 0.0)
        structural_reward_mode = (accuracy_reward_weight > 0.0) or (positive_accuracy_reward > 0.0)
        needs_digit_check = digit_mode or solution_set_mode
        needs_structural_check = (not digit_mode) and (not solution_set_mode) and (
            self.terminate_on_invalid
            or structural_reward_mode
        )
        need_sampled_patch = (not self.teacher_forcing) or needs_digit_check or needs_structural_check

        # predict the next patch conditioning
        log_prob = None
        log_prob_target = None
        log_prob_sample_var = None
        log_prob_mean_var = None
        if self.log_prob_reward_target == "ground_truth":
            log_prob_target = target_patch
        if self.log_prob_reward and self.log_prob_reward_mode == "per_step":
            num_samples = int(self.log_prob_reward_num_samples)
            decoder_forward_timer = _timing_start(timing, mask.device)
            decoder_out = self.generator.forward(
                history_latent,
                history_idx,
                query_idx=safe_query_idx,
                condition=condition,
                history_mask=history_mask,
                causal=True,
                cache=active_kv_cache,
            )
            _timing_end(
                timing, "env/logprob_decoder_forward", decoder_forward_timer, mask.device
            )
            query_len = safe_query_idx.shape[1]
            # Some generator adapters (e.g., MAR) expose a history latent size that
            # differs from the diffusion-conditioning width returned by forward().
            # Flatten using the runtime decoder output width to keep z/noise aligned.
            decoder_out_flat = decoder_out.view(-1, decoder_out.shape[-1])
            force_fp32_logprob = self.log_prob_reward_precision == "fp32"
            disable_autocast = (
                torch.autocast(device_type="cuda", enabled=False)
                if force_fp32_logprob and mask.device.type == "cuda"
                else nullcontext()
            )
            # Optionally force fp32 for the flow/log-prob divergence block.
            logprob_flow_timer = _timing_start(timing, mask.device)
            with disable_autocast:
                working_dtype = (
                    torch.float32 if force_fp32_logprob else decoder_out_flat.dtype
                )
                decoder_out_work = decoder_out_flat.to(dtype=working_dtype)
                if log_prob_target is not None:
                    if log_prob_target.dim() == 3:
                        if log_prob_target.shape[1] != query_len:
                            raise ValueError("log_prob_target sequence length mismatch.")
                        target_flat = log_prob_target.view(-1, self.generator.dim_patch)
                    elif log_prob_target.dim() == 2:
                        target_flat = log_prob_target
                    else:
                        raise ValueError(
                            "log_prob_target must have shape (B, N, dim_patch) or (B*N, dim_patch)."
                        )
                    if target_flat.shape[-1] != self.generator.dim_patch:
                        raise ValueError("log_prob_target has an unexpected patch dimension.")
                    if target_flat.shape[0] != decoder_out_work.shape[0]:
                        raise ValueError("log_prob_target batch size does not match decoder output.")
                    target_for_logprob = target_flat.to(dtype=working_dtype)
                    log_prob_fn = (
                        self.generator.flow_head.log_prob_compiled
                        if self.log_prob_reward_compile
                        else self.generator.flow_head.log_prob
                    )
                    logprob_eval_timer = _timing_start(timing, mask.device)
                    log_prob_flat = log_prob_fn(
                        x=target_for_logprob,
                        z=decoder_out_work,
                        use_jacfwd=self.log_prob_reward_jacfwd,
                        divergence_method=self.divergence_method,
                        hutchinson_noise_type=self.hutchinson_noise_type,
                        hutchinson_samples=self.hutchinson_samples,
                    )
                    _timing_end(
                        timing,
                        "env/logprob_log_prob_eval",
                        logprob_eval_timer,
                        mask.device,
                    )
                    if need_sampled_patch:
                        logprob_sample_timer = _timing_start(timing, mask.device)
                        sampled_flat = self.generator.flow_head.sample(
                            z=decoder_out_work,
                            cfg=1.0,
                        )
                        _timing_end(
                            timing,
                            "env/logprob_sample_head",
                            logprob_sample_timer,
                            mask.device,
                        )
                        sampled_patch = sampled_flat.view(
                            batch_size, query_len, self.generator.dim_patch
                        )
                        sampled_patch_latent = self.generator.to_latent(sampled_patch)
                    else:
                        sampled_patch = log_prob_target
                        sampled_patch_latent = None
                    log_prob = log_prob_flat.view(batch_size, query_len)
                else:
                    # estimates E_x[log p(x|z)] by resampling x at the same location.
                    decoder_out_rep = decoder_out_work.repeat(num_samples, 1)
                    noise_flat = None
                    if log_prob_noise_by_index is not None:
                        if log_prob_noise_by_index.shape[0] != num_samples:
                            raise ValueError("log_prob_noise_by_index num_samples mismatch.")
                        if log_prob_noise_by_index.shape[1] != batch_size:
                            raise ValueError("log_prob_noise_by_index batch size mismatch.")
                        if log_prob_noise_by_index.shape[2] != self.seq_len:
                            raise ValueError("log_prob_noise_by_index sequence length mismatch.")
                        if log_prob_noise_by_index.shape[3] != self.generator.dim_patch:
                            raise ValueError("log_prob_noise_by_index patch dimension mismatch.")
                        query_idx_tensor = safe_query_idx
                        index = query_idx_tensor.unsqueeze(0).unsqueeze(-1).expand(
                            num_samples,
                            batch_size,
                            query_idx_tensor.shape[1],
                            self.generator.dim_patch,
                        )
                        noise_selected = torch.gather(log_prob_noise_by_index, 2, index)
                        noise_flat = noise_selected.reshape(-1, self.generator.dim_patch).to(
                            dtype=working_dtype
                        )
                    # measure runtime of sampling + log_prob
                    # start_event = torch.cuda.Event(enable_timing=True)
                    # end_event = torch.cuda.Event(enable_timing=True)
                    # start_event.record()
                    sample_fn = (
                        self.generator.flow_head.sample_with_log_prob_compiled
                        if self.log_prob_reward_compile
                        else self.generator.flow_head.sample_with_log_prob
                    )
                    logprob_sample_timer = _timing_start(timing, mask.device)
                    sampled_flat, log_prob_flat = sample_fn(
                        z=decoder_out_rep,
                        cfg=1.0,
                        use_jacfwd=self.log_prob_reward_jacfwd,
                        divergence_method=self.divergence_method,
                        hutchinson_noise_type=self.hutchinson_noise_type,
                        hutchinson_samples=self.hutchinson_samples,
                        noise=noise_flat,
                    )
                    _timing_end(
                        timing,
                        "env/logprob_sample_with_log_prob",
                        logprob_sample_timer,
                        mask.device,
                    )
                    # end_event.record()
                    # torch.cuda.synchronize()
                    # elapsed_time_ms = start_event.elapsed_time(end_event)
                    # print(f"Flow head sample_with_log_prob time: {elapsed_time_ms:.2f} ms")
                    sampled_all = sampled_flat.view(
                        num_samples, batch_size, query_len, self.generator.dim_patch
                    )
                    log_prob_all = log_prob_flat.view(num_samples, batch_size, query_len)
                    if num_samples > 1:
                        log_prob_step_samples = log_prob_all.sum(dim=2)
                        log_prob_sample_var = log_prob_step_samples.var(
                            dim=0, unbiased=False
                        )
                        log_prob_mean_var = log_prob_sample_var / float(num_samples)
                    sampled_patch = sampled_all[0]
                    sampled_patch_latent = self.generator.to_latent(sampled_patch)
                    log_prob = log_prob_all.mean(dim=0)
            _timing_end(timing, "env/logprob_flow_block", logprob_flow_timer, mask.device)
        else:
            generate_timer = _timing_start(timing, mask.device)
            generate_kwargs = dict(
                history=history_latent,
                history_idx=history_idx,
                query_idx=safe_query_idx,
                condition=condition,
                cfg_scale=self.cfg_scale,
                history_mask=history_mask,
                cache=active_kv_cache,
            )
            generate_out = None
            if timing is not None:
                generate_out = self.generator.generate(
                    **generate_kwargs,
                    return_timing=True,
                )
            else:
                generate_out = self.generator.generate(**generate_kwargs)
            if (
                isinstance(generate_out, tuple)
                and len(generate_out) == 3
                and isinstance(generate_out[2], dict)
            ):
                sampled_patch, sampled_patch_latent, generator_timing = generate_out
                conditioning_time = float(generator_timing["conditioning_forward"])
                diffusion_time = float(generator_timing["diffusion_sample"])
                _add_timing(timing, "env/generator_conditioning", conditioning_time)
                _add_timing(timing, "env/diffusion_head_sample", diffusion_time)
            else:
                sampled_patch, sampled_patch_latent = generate_out
            _timing_end(timing, "env/generator_generate", generate_timer, mask.device)
        _ensure_finite_tensor(sampled_patch, "sampled_patch", step=t)
        _ensure_finite_tensor(sampled_patch_latent, "sampled_patch_latent", step=t)
        _ensure_finite_tensor(log_prob, "log_prob", step=t)
        # update mask: set the generated patch to 0 (only for active samples)
        flat_query_idx = flat_query_idx.to(device=mask.device)
        update_idx = safe_query_idx
        current_vals = mask.gather(1, update_idx)
        updated_vals = torch.where(
            active_mask.unsqueeze(1),
            torch.zeros_like(current_vals),
            current_vals,
        )
        mask.scatter_(1, update_idx, updated_vals)

        # per-step reward kept per sample (B,)
        predicted_patch = sampled_patch
        reward = torch.zeros(batch_size, device=mask.device, dtype=predicted_patch.dtype)
        diffusion_loss = None


        if self.diffusion_reward and self.diffusion_reward_mode == "per_step":
            diffusion_timer = _timing_start(timing, mask.device)
            # compute diffusion model reward for the generated patch
            diffusion_loss = self.generator.train_step(
                history_latent,
                history_idx,
                safe_query_idx,
                condition=condition,
                target=target_patch,
                history_mask=history_mask,
                deterministic_loss=True,
                return_per_sample=True,
            )
            reward = reward - diffusion_loss * self.diffusion_reward_scale
            _timing_end(timing, "env/diffusion_reward", diffusion_timer, mask.device)
            _ensure_finite_tensor(diffusion_loss, "diffusion_loss", step=t)
        if self.log_prob_reward and log_prob is not None:
            # Overwrite contribution for regenerated patch indices so reward reflects
            # only the latest ("final") log-prob per patch location.
            prev_log_prob = log_prob_per_patch.gather(1, safe_query_idx)
            delta_log_prob = torch.where(
                active_mask.unsqueeze(1),
                log_prob - prev_log_prob,
                torch.zeros_like(log_prob),
            )
            updated_log_prob = torch.where(
                active_mask.unsqueeze(1),
                log_prob,
                prev_log_prob,
            )
            log_prob_per_patch.scatter_(1, safe_query_idx, updated_log_prob)

            log_prob_delta_per_sample = delta_log_prob.sum(dim=1)
            reward = reward + log_prob_delta_per_sample * self.log_prob_reward_scale
            # Keep this diagnostic aligned with the effective final-score objective.
            accumulated_log_probs = accumulated_log_probs + log_prob_delta_per_sample

        if query_len > 1 and (
            needs_digit_check
            or needs_structural_check
            or self.terminate_on_invalid
            or positive_accuracy_reward
            or positive_digit_accuracy_reward
            or self.negative_accuracy_penalty
        ):
            raise NotImplementedError(
                "K-action policy mode currently supports log-prob and diffusion rewards only."
            )

        # Track validity per-sample. In "digit" mode, validity means "all predicted digits so far
        # match the ground truth". In structural mode, validity means either
        # solvability ("solvable") or local row/col/box consistency ("local").
        validity_timer = _timing_start(timing, mask.device)
        if solution_set_mode and digit_mode:
            raise ValueError(
                "Solution-set validation cannot be combined with digit-accuracy rewards."
            )
        if digit_mode and structural_reward_mode:
            raise ValueError(
                "Enable either digit-accuracy rewards or structural validity rewards, not both."
            )

        valid_bool = prev_valid
        valid_per_sample = valid_bool.float()

        if needs_digit_check:
            if gt_digits is None:
                raise ValueError(
                    "Digit or solution-set accuracy mode enabled but ground-truth digits were not provided."
                )
            if int(self.generator.patch_size) != 1:
                raise ValueError("Digit or solution-set accuracy mode requires patch_size=1.")
            from src.mnist_sudoku_evaluation import MNISTSudokuEvaluation
            if not hasattr(self, "sudoku_evaluator"):
                self.sudoku_evaluator = MNISTSudokuEvaluation(
                    self.classifier_path,
                    device=self.device,
                )
            if getattr(self.sudoku_evaluator, "uses_latent_classifier", False):
                cell_latents = predicted_patch.view(
                    batch_size, self.generator.dim_patch, 1, 1
                )
                pred_cell_digit = self.sudoku_evaluator.classify_latents(cell_latents).view(batch_size)
            else:
                if self.vae is None:
                    raise ValueError("Pixel classifier requires a VAE to decode latents.")
                latents = predicted_patch
                scale = getattr(self.vae, "scale_factor", None)
                if scale is not None:
                    latents = latents / scale
                decoded = self.vae.decode(latents)
                decoded = decoded.add(1).div(2).clamp(0, 1)
                logits = self.sudoku_evaluator.classifier(decoded)
                pred_cell_digit = self.sudoku_evaluator._logits_to_digits(
                    logits, batch_size, 1, 1
                ).view(batch_size)
            if digit_mode:
                flat_gt_digits = gt_digits.view(batch_size, -1)
                gt_cell_digit = flat_gt_digits[batch_indices, query_idx.view(-1)]
                digit_correct = pred_cell_digit.eq(gt_cell_digit)
                digit_correct = torch.where(
                    active_mask, digit_correct, torch.ones_like(digit_correct)
                )
                valid_bool = torch.logical_and(prev_valid, digit_correct)
                valid_per_sample = valid_bool.float()
                if digit_accuracy_weight > 0.0:
                    denom = ((1 - self.given_ratio) * self.seq_len).clamp_min(1)
                    step_weight = digit_accuracy_weight / denom
                    reward = reward + valid_per_sample * step_weight

        if needs_digit_check and solution_set_mode:
            if solution_set is None or solution_mask is None:
                raise ValueError("Solution-set validation is missing cached solutions.")
            solution_set_flat = solution_set.reshape(batch_size, solution_set.shape[1], -1)
            idx_expanded = flat_query_idx.view(batch_size, 1, 1).expand(
                -1, solution_set_flat.shape[1], 1
            )
            solution_digits = solution_set_flat.gather(2, idx_expanded).squeeze(-1)
            match = solution_digits.eq(pred_cell_digit.view(batch_size, 1))
            updated_mask = solution_mask & match
            solution_mask = torch.where(
                active_mask.view(batch_size, 1), updated_mask, solution_mask
            )
            solution_alive = solution_mask.any(dim=1)
            valid_bool = torch.logical_and(prev_valid, solution_alive)
            valid_per_sample = valid_bool.float()
            if accuracy_reward_weight > 0.0:
                denom = ((1 - self.given_ratio) * self.seq_len).clamp_min(1)
                step_weight = accuracy_reward_weight / denom
                reward = reward + valid_per_sample * step_weight

        if needs_structural_check:
            from src.mnist_sudoku_evaluation import MNISTSudokuEvaluation
            if not hasattr(self, "sudoku_evaluator"):
                self.sudoku_evaluator = MNISTSudokuEvaluation(
                    self.classifier_path,
                    device=self.device,
                )
            # Build a partial canvas by scattering known patches + the newly predicted patch.
            if history_mask is None:
                hist_mask = torch.ones_like(history_idx, dtype=torch.bool)
            else:
                hist_mask = history_mask.to(device=history_idx.device, dtype=torch.bool)
            eval_patches = torch.cat([history, predicted_patch.unsqueeze(1)], dim=1)
            eval_idx = torch.cat([history_idx, flat_query_idx.view(batch_size, 1)], dim=1)
            eval_mask = torch.cat([hist_mask, active_mask.view(batch_size, 1)], dim=1)
            canonical = self.generator.scatter_to_canonical(eval_patches, eval_idx, mask=eval_mask)
            generated_images = self.generator.unpatchify(
                canonical,
                self.generator.patch_size,
                self.image_size,
                self.image_size,
            )
            if getattr(self.sudoku_evaluator, "uses_latent_classifier", False):
                pred_digits = self.sudoku_evaluator.classify_latents(generated_images)
            else:
                if self.vae is None:
                    raise ValueError("Pixel classifier requires a VAE to decode latents.")
                latents = generated_images
                scale = getattr(self.vae, "scale_factor", None)
                if scale is not None:
                    latents = latents / scale
                decoded = self.vae.decode(latents)
                decoded = decoded.add(1).div(2).clamp(0, 1)
                pred_digits = self.sudoku_evaluator.classify_digits(decoded)
            mask_grid = mask.view(mask.shape[0], 9, 9)
            observed_mask = mask_grid.logical_not()
            if self.validity_mode == "solvable":
                valid = self.sudoku_evaluator.is_solvable_sudoku(
                    pred_digits,
                    pred_mask=observed_mask,
                )
            else:
                valid = self.sudoku_evaluator.is_valid_partial_sudoku(
                    pred_digits,
                    pred_mask=observed_mask,
                )
            valid_bool = torch.logical_and(prev_valid, valid)
            valid_per_sample = valid_bool.float()
            if accuracy_reward_weight > 0.0:
                denom = ((1 - self.given_ratio) * self.seq_len).clamp_min(1)
                step_weight = accuracy_reward_weight / denom
                reward = reward + valid_per_sample * step_weight

        # Early termination when Sudoku becomes invalid
        if self.terminate_on_invalid:
            done_by_invalid = torch.logical_not(valid_bool)
            if self.negative_accuracy_penalty:
                reward = reward + done_by_invalid.float() * self.negative_accuracy_penalty
        else:
            done_by_invalid = torch.zeros_like(done_mask)
        _ensure_finite_tensor(reward, "reward", step=t)
        _ensure_finite_tensor(accumulated_log_probs, "accumulated_log_probs", step=t)
        _timing_end(timing, "env/validity_checks", validity_timer, mask.device)

        # update history
        history_update_timer = _timing_start(timing, mask.device)
        if self.teacher_forcing:
            new_patch = target_patch
            # encode target patch to latent space
            target_latent_patch = self.generator.to_latent(new_patch)
        else:
            new_patch = sampled_patch
            target_latent_patch = sampled_patch_latent
        # avoid updating samples that were already done before this step
        active_patch_mask = active_mask.view(batch_size, 1, 1)
        new_patch = torch.where(active_patch_mask, new_patch, torch.zeros_like(new_patch))
        target_latent_patch = torch.where(active_patch_mask, target_latent_patch, torch.zeros_like(target_latent_patch))
        if new_patch.dtype != history.dtype:
            new_patch = new_patch.to(dtype=history.dtype)
        if target_latent_patch.dtype != history_latent.dtype:
            target_latent_patch = target_latent_patch.to(dtype=history_latent.dtype)
        if history_mask is None:
            history_mask = torch.ones(
                history_idx.shape[0],
                history_idx.shape[1],
                device=history_idx.device,
                dtype=torch.bool,
            )

        overwrite_happened = False
        only_revisit = False
        if query_len == 1:
            valid_counts = history_mask.sum(dim=1).to(dtype=torch.long)
            has_history = valid_counts > 0
            last_pos = (valid_counts - 1).clamp(min=0)
            if history_idx.shape[1] > 0:
                last_idx_raw = history_idx[batch_indices, last_pos]
            else:
                last_idx_raw = torch.full_like(flat_query_idx, -1)
            last_idx = torch.where(
                has_history,
                last_idx_raw,
                torch.full_like(flat_query_idx, -1),
            )
            revisit_rows = (
                active_mask
                & (current_vals.squeeze(1) == 0)
                & has_history
                & (flat_query_idx == last_idx)
            )
            overwrite_happened = bool(revisit_rows.any().item())
            non_revisit_rows = active_mask & (~revisit_rows)
            only_revisit = overwrite_happened and (not bool(non_revisit_rows.any().item()))

            write_pos = valid_counts.clone()
            write_pos[revisit_rows] = last_pos[revisit_rows]
            need_extend = non_revisit_rows & (write_pos >= history.shape[1])
            if bool(need_extend.any()):
                history_pad = history.new_zeros(history.shape[0], 1, history.shape[-1])
                history_latent_pad = history_latent.new_zeros(
                    history_latent.shape[0], 1, history_latent.shape[-1]
                )
                history_idx_pad = history_idx.new_full((history_idx.shape[0], 1), -1)
                history_mask_pad = history_mask.new_zeros(history_mask.shape[0], 1)
                history = torch.cat(
                    [history, history_pad],
                    dim=1,
                )
                history_latent = torch.cat(
                    [history_latent, history_latent_pad],
                    dim=1,
                )
                history_idx = torch.cat(
                    [history_idx, history_idx_pad],
                    dim=1,
                )
                history_mask = torch.cat(
                    [history_mask, history_mask_pad],
                    dim=1,
                )

            active_rows = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
            if active_rows.numel() > 0:
                write_pos_active = write_pos[active_rows]
                history[active_rows, write_pos_active] = new_patch.squeeze(1)[active_rows]
                history_latent[active_rows, write_pos_active] = target_latent_patch.squeeze(1)[active_rows]
                history_idx[active_rows, write_pos_active] = flat_query_idx[active_rows]
                history_mask[active_rows, write_pos_active] = True
        else:
            history = torch.cat([history, new_patch], dim=1)
            history_latent = torch.cat([history_latent, target_latent_patch], dim=1)
            appended_idx = torch.where(
                active_mask.view(batch_size, 1),
                safe_query_idx,
                torch.full_like(safe_query_idx, -1),
            )
            history_idx = torch.cat([history_idx, appended_idx], dim=1)
            history_mask = torch.cat(
                [history_mask, active_mask.view(batch_size, 1).expand(-1, query_len)], dim=1
            )

        cache_rewind_one = overwrite_happened and only_revisit
        cache_reset_needed = overwrite_happened and (not cache_rewind_one)
        next_kv_cache = active_kv_cache
        if cache_rewind_one:
            rewound = _rewind_generator_kv_cache_one(active_kv_cache)
            if not rewound:
                cache_reset_needed = True
        if cache_reset_needed:
            next_kv_cache = self.generator.init_kv_cache()

        # once invalid, remain invalid
        valid_bool = torch.logical_and(state['valid'].to(torch.bool), valid_bool)
        done_mask = torch.logical_or(done_mask, done_by_invalid)
        # Horizon when no patches remain to generate; still fall back to t limit as a safety net.
        done_by_horizon = mask.sum(dim=1) == 0
        done_mask = torch.logical_or(done_mask, done_by_horizon)

        # zero out rewards for samples that were already finished before this step
        reward = torch.where(active_mask, reward, torch.zeros_like(reward))
        _timing_end(timing, "env/history_update", history_update_timer, mask.device)

        done = bool(done_mask.all() or t == self.seq_len - 1)
        if done and sudoku_mode:
            final_eval_timer = _timing_start(timing, mask.device)
            if solution_set_mode and solution_mask is not None:
                final_valid = solution_mask.any(dim=1)
            else:
                # scatter history back to spatial order and unpatchify. The generator
                # now returns images in canonical B,C,H,W order.
                history_mask_tensor = history_mask if history_mask is not None else None
                canvas = self.generator.scatter_to_canonical(history, history_idx, mask=history_mask_tensor)
                canvas = self.generator.unpatchify(
                    canvas,
                    self.generator.patch_size,
                    self.image_size,
                    self.image_size,
                )
                from src.mnist_sudoku_evaluation import MNISTSudokuEvaluation
                if not hasattr(self, "sudoku_evaluator"):
                    self.sudoku_evaluator = MNISTSudokuEvaluation(
                        self.classifier_path,
                        device=self.device,
                    )
                if getattr(self.sudoku_evaluator, "uses_latent_classifier", False):
                    pred_digits = self.sudoku_evaluator.classify_latents(canvas)
                else:
                    if self.vae is None:
                        raise ValueError("Pixel classifier requires a VAE to decode latents.")
                    latents = canvas
                    scale = getattr(self.vae, "scale_factor", None)
                    if scale is not None:
                        latents = latents / scale
                    decoded = self.vae.decode(latents)
                    decoded = decoded.add(1).div(2).clamp(0, 1)
                    pred_digits = self.sudoku_evaluator.classify_digits(decoded)
                final_valid, _, final_l1 = self.sudoku_evaluator.is_valid_sudoku_with_mask(
                    pred_digits
                )
            final_valid = torch.where(active_mask, final_valid, valid_bool)
            valid_bool = torch.logical_and(valid_bool, final_valid)
            valid_per_sample = valid_bool.float()

            # terminal reward: only accuracy bonus when enabled
            if positive_accuracy_reward:
                reward = reward + valid_per_sample * positive_accuracy_reward
            if digit_mode and positive_digit_accuracy_reward:
                reward = reward + valid_per_sample * positive_digit_accuracy_reward
            if self.negative_accuracy_penalty:
                remaining_invalid = torch.logical_and(torch.logical_not(valid_bool), torch.logical_not(done_by_invalid))
                reward = reward + remaining_invalid.float() * self.negative_accuracy_penalty
            _timing_end(timing, "env/final_sudoku_eval", final_eval_timer, mask.device)

        next_state = {
            'history': history,
            'history_latent': history_latent,
            'history_idx': history_idx,
            'history_mask': history_mask,
            'mask': mask,
            'gt_image': state['gt_image'],
            'gt': state['gt_image'],
            'gt_patches': state['gt_patches'],
            'condition': condition,
            'gt_digits': gt_digits,
            'given_mask': given_mask,
            'kv_cache': next_kv_cache,
            'solution_set': solution_set,
            'solution_mask': solution_mask,
            'valid': valid_bool,
            'done_mask': done_mask,
            'accumulated_log_probs': accumulated_log_probs,
            'log_prob_per_patch': log_prob_per_patch,
            'log_prob_noise_by_index': log_prob_noise_by_index,
            'policy_cache_needs_reset': cache_reset_needed,
            'policy_cache_rewind_one': cache_rewind_one,
            'log_prob_sample_var': log_prob_sample_var,
            'log_prob_mean_var': log_prob_mean_var,
            'final_l1': final_l1,
        }

        self.mask = mask
        _timing_end(timing, "env/step_total", step_timer, mask.device)
        return next_state, reward, done, diffusion_loss
    
    def rand_action(self):
        """
        Sample a random action (patch index) from the available patches.
        """
        mask = self.mask
        batch_size = mask.shape[0]
        device = mask.device
        actions = []
        for b in range(batch_size):
            available = torch.nonzero(mask[b] > 0, as_tuple=False).squeeze(-1)
            if available.numel() == 0:
                raise RuntimeError("No available actions remaining to sample.")
            rand_idx = torch.randint(0, available.size(0), (1,), device=device)
            actions.append(available[rand_idx])
        return torch.stack(actions, dim=0).squeeze(-1)
