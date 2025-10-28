"""
Hydra-driven training entry point for the pointer-based policy using PPO.

Run example:
    python train_policy.py generator_checkpoint=/path/to/checkpoint.pt freeze_generator=true
"""

from __future__ import annotations

import time
import math
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, Callable

import hydra
from hydra.utils import get_class, instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image

from src.decoder_generator import ArbitraryOrderDecoder, ArbitraryOrderGenerator
from src.env import Environment
from src.policy import PointerPlanner


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pretrained_generator(
    checkpoint_path: Path,
    device: torch.device,
    freeze: bool,
) -> Tuple[ArbitraryOrderGenerator, Dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location=device)
    if not isinstance(payload, dict) or "model" not in payload:
        raise ValueError("Checkpoint must contain a 'model' state_dict and configuration.")

    config = payload.get("config")
    if config is None or "model" not in config:
        raise ValueError("Checkpoint config is missing the 'model' section required for reconstruction.")

    model_cfg = config["model"]
    img_size = int(model_cfg["img_size"])
    patch_size = int(model_cfg["patch_size"])
    img_chs = int(model_cfg["img_chs"])
    dim_latent = int(model_cfg["dim_latent"])
    dim_patch = patch_size * patch_size * img_chs
    num_patches = (img_size // patch_size) ** 2
    use_class_conditioning = bool(model_cfg.get("use_class_conditioning", True))

    decoder = ArbitraryOrderDecoder(
        dim_latent=dim_latent,
        depth=int(model_cfg.get("decoder_depth", 4)),
        heads=int(model_cfg.get("decoder_num_heads", 8)),
        ff_mult=float(model_cfg.get("mlp_ratio", 4.0)),
        dropout=float(model_cfg.get("dropout", 0.0)),
        flash=bool(model_cfg.get("flash_attention", False)),
    )
    print(model_cfg)
    generator = ArbitraryOrderGenerator(
        decoder=decoder,
        N_patches=num_patches,
        patch_size=patch_size,
        n_classes=int(model_cfg["n_classes"]),
        dim_latent=dim_latent,
        dim_patch=dim_patch,
        positional_embedding=model_cfg.get("positional_embedding", "learned"),
        num_diffusion_steps=int(model_cfg.get("num_diffusion_steps", 10)),
        diffusion_depth=int(model_cfg.get("diffusion_depth", 4)),
        diffusion_width=int(model_cfg.get("diffusion_width", 128)),
        use_class_conditioning=use_class_conditioning,
    ).to(device)    

    generator.load_state_dict(payload["model"])

    if freeze:
        generator.requires_grad_(False)
        generator.eval()

    return generator, model_cfg


def build_dataloader(
    data_cfg: DictConfig,
    image_size: int,
    img_channels: int,
    batch_size: int,
    num_workers: int,
) -> DataLoader:
    mean = [0.5] * img_channels
    std = [0.5] * img_channels
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )

    dataset_cls = get_class(data_cfg.dataset)
    download_flag = bool(getattr(data_cfg, "download", True))
    shuffle_flag = True
    if "train" in data_cfg and "shuffle" in data_cfg.train:
        shuffle_flag = bool(data_cfg.train.shuffle)
    root_path = to_absolute_path(str(data_cfg.root))
    dataset = dataset_cls(
        root=root_path,
        train=True,
        download=download_flag,
        transform=transform,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=torch.cuda.is_available(),
    )


def compute_gae(
    rewards: Tensor,
    values: Tensor,
    dones: Tensor,
    gamma: float,
    gae_lambda: float,
) -> Tuple[Tensor, Tensor]:
    """
    rewards, values, dones: shape (T, B)
    Returns: advantages, returns (both (T, B))
    """
    T, B = rewards.shape
    values_ext = torch.cat(
        [values, torch.zeros(1, B, device=values.device, dtype=values.dtype)],
        dim=0,
    )
    advantages = torch.zeros_like(values)
    gae = torch.zeros(B, device=values.device, dtype=values.dtype)

    for t in reversed(range(T)):
        mask = 1.0 - dones[t].float()
        delta = rewards[t] + gamma * values_ext[t + 1] * mask - values_ext[t]
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages, returns


def _prepare_history_batch(
    histories: List[Tensor],
    history_indices: List[Tensor],
    selection: torch.Tensor,
    dim_patch: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor]:
    if selection.numel() == 0:
        return (
            torch.zeros(0, 0, dim_patch, device=device),
            torch.zeros(0, 0, dtype=torch.long, device=device),
            torch.zeros(0, 0, dtype=torch.bool, device=device),
        )

    selected_histories = [histories[i] for i in selection.tolist()]
    selected_indices = [history_indices[i] for i in selection.tolist()]
    max_len = max((hist.shape[0] for hist in selected_histories), default=0)
    batch_size = len(selected_histories)

    if max_len == 0:
        history_batch = torch.zeros(batch_size, 0, dim_patch, device=device)
        index_batch = torch.zeros(batch_size, 0, dtype=torch.long, device=device)
        mask_batch = torch.zeros(batch_size, 0, dtype=torch.bool, device=device)
        return history_batch, index_batch, mask_batch

    history_batch = torch.zeros(batch_size, max_len, dim_patch, device=device)
    index_batch = torch.full((batch_size, max_len), -1, dtype=torch.long, device=device)
    mask_batch = torch.zeros(batch_size, max_len, dtype=torch.bool, device=device)
    for row, (hist_row, idx_row) in enumerate(zip(selected_histories, selected_indices)):
        length = hist_row.shape[0]
        if length > 0:
            history_batch[row, :length] = hist_row.to(device)
            index_batch[row, :length] = idx_row.to(device)
            mask_batch[row, :length] = True
    return history_batch, index_batch, mask_batch




def render_policy_rollout(
    policy: PointerPlanner,
    generator: ArbitraryOrderGenerator,
    labels: Tensor,
    meta: Dict[str, int],
    *,
    sample_mode: str = "greedy",
) -> Tuple[Tensor, Tensor]:
    device = next(generator.parameters()).device
    dtype = next(generator.parameters()).dtype
    labels = labels.to(device=device, dtype=torch.long)
    batch_size = labels.shape[0]

    was_policy_train = policy.training
    was_generator_train = generator.training
    policy.eval()
    generator.eval()

    num_patches = meta["num_patches"]
    dim_patch = meta["dim_patch"]
    patch_size = meta["patch_size"]
    image_size = meta["image_size"]

    mask = torch.ones(batch_size, num_patches, dtype=torch.bool, device=device)
    history_patches = torch.empty(batch_size, 0, dim_patch, device=device, dtype=dtype)
    history_latents = torch.empty(batch_size, 0, generator.dim_latent, device=device, dtype=dtype)
    history_idx = torch.empty(batch_size, 0, dtype=torch.long, device=device)
    generated_patches = torch.ones(batch_size, num_patches, dim_patch, device=device, dtype=dtype) * 0.5
    frames: List[Tensor] = []

    with torch.no_grad():
        for _step in range(num_patches):
            dist, _ = policy(
                history_patches,
                history_idx,
                mask,
                labels,
            )
            if sample_mode == "greedy":
                action = torch.argmax(dist.probs, dim=-1)
            else:
                action = dist.sample()

            query_idx = action.unsqueeze(1)
            sampled_patch, sampled_patch_latent = generator.generate(
                history_latents,
                history_idx,
                query_idx=query_idx,
                condition=labels,
            )

            batch_indices = torch.arange(batch_size, device=device)
            generated_patches[batch_indices, action] = sampled_patch.squeeze(1)
            history_patches = torch.cat([history_patches, sampled_patch], dim=1)
            history_latents = torch.cat([history_latents, sampled_patch_latent], dim=1)
            history_idx = torch.cat([history_idx, query_idx], dim=1)
            mask[batch_indices, action] = False

            frame = generator.unpatchify(generated_patches, patch_size, image_size, image_size).clamp(0.0, 1.0)
            frames.append(frame.detach().cpu())

    if was_policy_train:
        policy.train()
    if was_generator_train:
        generator.train()

    frame_stack = torch.stack(frames, dim=0)
    final_images = frame_stack[-1]
    return final_images, frame_stack


def save_animation(frames: Tensor, path: Path, fps: float) -> None:
    if frames.ndim != 4:
        raise ValueError("Expected frames tensor with shape (steps, C, H, W).")
    to_pil = transforms.ToPILImage()
    pil_frames = [to_pil(frame) for frame in frames]
    if not pil_frames:
        return
    duration_ms = max(1, int(1000.0 / fps)) if fps > 0 else 250
    first, *rest = pil_frames
    first.save(
        path,
        save_all=True,
        append_images=rest,
        duration=duration_ms,
        loop=0,
    )


def _normalize_metrics(metrics: Dict[str, Any]) -> Dict[str, float]:
    normalized: Dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                value = value.item()
            else:
                continue
        try:
            normalized[key] = float(value)
        except (TypeError, ValueError):
            continue
    return normalized


class CheckpointManager:
    def __init__(self, cfg: Optional[DictConfig]) -> None:
        self.enabled = bool(cfg and cfg.get("enabled", True))
        if not self.enabled:
            return

        dir_cfg = cfg.get("dir", "checkpoints")
        self.directory = Path(to_absolute_path(str(dir_cfg))).expanduser()
        self.directory.mkdir(parents=True, exist_ok=True)

        self.interval = int(cfg.get("interval", 0))
        self.keep_last = max(0, int(cfg.get("keep_last", 0)))
        self.save_best = bool(cfg.get("save_best", False))
        self.best_metric = cfg.get("best_metric", None)
        self.best_mode = str(cfg.get("best_mode", "max")).lower()
        if self.best_mode not in {"max", "min"}:
            raise ValueError("checkpoint.best_mode must be 'max' or 'min'.")
        # avoid name collision with the `save_final` method
        self.save_final_flag = bool(cfg.get("save_final", True))

        self._saved_paths: List[Path] = []
        self._best_value: Optional[float] = None
        self._best_path: Optional[Path] = None

    def save_step(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> None:
        if not self.enabled:
            return

        normalized_metrics = _normalize_metrics(metrics)
        payload: Optional[Dict[str, Any]] = None

        if self.interval > 0 and step % self.interval == 0:
            payload = payload_fn()
            path = self.directory / f"checkpoint_step_{step:06d}.pt"
            self._save(path, payload, normalized_metrics)
            self._saved_paths.append(path)
            self._prune_old()

        self._maybe_save_best(step, payload_fn, payload, normalized_metrics)

    def save_final(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> None:
        if not (self.enabled and self.save_final_flag):
            return
        payload = payload_fn()
        normalized_metrics = _normalize_metrics(metrics)
        final_path = self.directory / "checkpoint_final.pt"
        self._save(final_path, payload, normalized_metrics)

    def save_to_path(
        self,
        path: Path,
        payload_fn: Callable[[], Dict[str, Any]],
        metrics: Dict[str, Any],
    ) -> None:
        payload = payload_fn()
        normalized_metrics = _normalize_metrics(metrics)
        path = path.expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._save(path, payload, normalized_metrics)

    def _save(
        self,
        path: Path,
        payload: Dict[str, Any],
        metrics: Dict[str, float],
    ) -> None:
        payload_to_save = dict(payload)
        payload_to_save["metrics"] = metrics
        torch.save(payload_to_save, path)

    def _prune_old(self) -> None:
        if self.keep_last <= 0:
            return
        while len(self._saved_paths) > self.keep_last:
            oldest = self._saved_paths.pop(0)
            try:
                oldest.unlink()
            except OSError:
                pass

    def _maybe_save_best(
        self,
        step: int,
        payload_fn: Callable[[], Dict[str, Any]],
        cached_payload: Optional[Dict[str, Any]],
        metrics: Dict[str, float],
    ) -> None:
        if not (self.enabled and self.save_best and self.best_metric):
            return
        if self.best_metric not in metrics:
            return

        current_value = metrics[self.best_metric]
        if self._best_value is None:
            is_better = True
        elif self.best_mode == "max":
            is_better = current_value > self._best_value
        else:
            is_better = current_value < self._best_value

        if not is_better:
            return

        self._best_value = current_value
        payload = cached_payload if cached_payload is not None else payload_fn()
        best_path = self.directory / "checkpoint_best.pt"
        self._save(best_path, payload, metrics)
        self._best_path = best_path


def collect_episode(
    env: Environment,
    policy: PointerPlanner,
    device: torch.device,
) -> Dict[str, Any]:
    
    state = env.reset()
    batch_size = state["mask"].shape[0]
    initial_condition = state.get("condition")
    has_condition = initial_condition is not None

    histories: List[Tensor] = []
    history_indices: List[Tensor] = []
    masks: List[Tensor] = []
    actions: List[Tensor] = []
    log_probs: List[Tensor] = []
    values: List[Tensor] = []
    rewards: List[Tensor] = []
    dones: List[Tensor] = []
    conditions: List[Tensor] = []

    for t in range(env.seq_len):
        history = state["history"].to(device)
        history_idx = state["history_idx"].to(device=device, dtype=torch.long)
        mask = (state["mask"] > 0).to(device)
        condition_tensor = state.get("condition")
        if has_condition:
            if condition_tensor is None:
                raise ValueError("Policy expected class labels but received None from the environment.")
            condition = condition_tensor.to(device=device, dtype=torch.long)
        else:
            condition = None

        dist, value = policy(history, history_idx, mask, condition)
        action = dist.sample()
        log_prob = dist.log_prob(action)

        next_state, reward, done = env.step(state, action, t)

        if isinstance(reward, Tensor):
            reward_tensor = reward.to(device, dtype=torch.float32)
            if reward_tensor.dim() == 0:
                reward_tensor = reward_tensor.expand(batch_size)
        else:
            reward_tensor = torch.full(
                (batch_size,),
                float(reward),
                device=device,
                dtype=torch.float32,
            )

        histories.append(history.detach())
        history_indices.append(history_idx.detach())
        masks.append(mask.detach())
        actions.append(action.detach())
        log_probs.append(log_prob.detach())
        values.append(value.detach())
        rewards.append(reward_tensor.detach())
        dones.append(torch.full((batch_size,), bool(done), device=device))
        if has_condition and isinstance(condition, torch.Tensor):
            conditions.append(condition.detach())

        state = next_state
        if done:
            break

    trajectory = {
        "histories": histories,
        "history_idx": history_indices,
        "masks": masks,
        "actions": torch.stack(actions),      # (T, B)
        "log_probs": torch.stack(log_probs),  # (T, B)
        "values": torch.stack(values),        # (T, B)
        "rewards": torch.stack(rewards),      # (T, B)
        "dones": torch.stack(dones),          # (T, B)
        "conditions": torch.stack(conditions) if has_condition else None,
    }
    return trajectory


def ppo_update(
    policy: PointerPlanner,
    optimiser: torch.optim.Optimizer,
    trajectory: Dict[str, Any],
    advantages: Tensor,
    returns: Tensor,
    ppo_cfg: DictConfig,
    dim_patch: int,
) -> Dict[str, float]:
    actions: Tensor = trajectory["actions"]        # (T, B)
    old_log_probs: Tensor = trajectory["log_probs"]  # (T, B)
    value_preds: Tensor = trajectory["values"]     # (T, B)
    histories: List[Tensor] = trajectory["histories"]
    history_indices: List[Tensor] = trajectory["history_idx"]
    masks: List[Tensor] = trajectory["masks"]
    conditions_tensor = trajectory.get("conditions")
    has_condition = conditions_tensor is not None

    T, batch_size = actions.shape
    total_steps = T * batch_size

    actions_flat = actions.reshape(total_steps)
    old_log_flat = old_log_probs.reshape(total_steps).detach()
    adv_flat = advantages.reshape(total_steps).detach()
    ret_flat = returns.reshape(total_steps).detach()
    value_flat = value_preds.reshape(total_steps).detach()
    condition_flat = (
        conditions_tensor.reshape(total_steps).to(actions_flat.device, dtype=torch.long)
        if has_condition
        else None
    )

    mask_entries: List[Tensor] = []
    history_entries: List[Tensor] = []
    history_idx_entries: List[Tensor] = []
    for t in range(T):
        hist_t = histories[t]
        idx_t = history_indices[t]
        mask_t = masks[t]
        for b in range(batch_size):
            history_entries.append(hist_t[b])
            history_idx_entries.append(idx_t[b])
            mask_entries.append(mask_t[b])

    mask_flat = torch.stack(mask_entries, dim=0) > 0

    mb_size = int(ppo_cfg.minibatch_size)
    clip_coef = float(ppo_cfg.clip_coef)
    vf_clip_coef = float(getattr(ppo_cfg, "vf_clip_coef", clip_coef))
    ent_coef = float(ppo_cfg.entropy_coef)
    vf_coef = float(ppo_cfg.value_coef)
    max_grad_norm = float(ppo_cfg.max_grad_norm)

    stats = {
        "policy_loss": 0.0,
        "value_loss": 0.0,
        "entropy": 0.0,
        "approx_kl": 0.0,
        "clipfrac": 0.0,
        "updates": 0,
    }

    for _ in range(int(ppo_cfg.ppo_epochs)):
        permutation = torch.randperm(total_steps, device=actions_flat.device)
        for start in range(0, total_steps, mb_size):
            mb_idx = permutation[start : start + mb_size]
            if mb_idx.numel() == 0:
                continue

            history_batch, history_idx_batch, history_mask_batch = _prepare_history_batch(
                history_entries,
                history_idx_entries,
                mb_idx,
                dim_patch=dim_patch,
                device=actions_flat.device,
            )
            mask_batch = mask_flat[mb_idx].to(actions_flat.device)
            action_mb = actions_flat[mb_idx]
            old_log_mb = old_log_flat[mb_idx]
            adv_mb = adv_flat[mb_idx]
            ret_mb = ret_flat[mb_idx]
            value_prev_mb = value_flat[mb_idx]
            condition_mb = condition_flat[mb_idx] if has_condition else None

            dist_mb, value_mb = policy(
                history_batch,
                history_idx_batch,
                mask_batch,
                condition_mb,
                history_mask=history_mask_batch,
            )
            logprob_mb = dist_mb.log_prob(action_mb)
            entropy_mb = dist_mb.entropy().mean()

            ratio = torch.exp(logprob_mb - old_log_mb)
            clipped_ratio = torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
            policy_loss = -torch.min(ratio * adv_mb, clipped_ratio * adv_mb).mean()

            if vf_clip_coef is not None and vf_clip_coef > 0.0:
                v_clipped = value_prev_mb + (value_mb - value_prev_mb).clamp(-vf_clip_coef, vf_clip_coef)
                v_loss_unclipped = (value_mb - ret_mb).pow(2)
                v_loss_clipped = (v_clipped - ret_mb).pow(2)
                value_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()
            else:
                value_loss = 0.5 * (value_mb - ret_mb).pow(2).mean()

            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_mb

            optimiser.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
            optimiser.step()

            with torch.no_grad():
                approx_kl = (old_log_mb - logprob_mb).mean().clamp_min(0.0)
                clip_fraction = (torch.abs(ratio - 1.0) > clip_coef).float().mean()

            stats["policy_loss"] += policy_loss.item()
            stats["value_loss"] += value_loss.item()
            stats["entropy"] += entropy_mb.item()
            stats["approx_kl"] += approx_kl.item()
            stats["clipfrac"] += clip_fraction.item()
            stats["updates"] += 1

    if stats["updates"] > 0:
        scale = 1.0 / stats["updates"]
        for key in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac"):
            stats[key] *= scale
    return stats


@hydra.main(config_path="config", config_name="policy_train", version_base=None)
def main(cfg: DictConfig) -> None:
    print(OmegaConf.to_yaml(cfg, resolve=True))

    if cfg.generator_checkpoint in (None, "???"):
        raise ValueError("Set `generator_checkpoint` to a pretrained checkpoint path.")

    device_str = cfg.run.device
    if cfg.run.device.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    set_seed(int(cfg.run.seed))

    checkpoint_path = Path(to_absolute_path(str(cfg.generator_checkpoint)))
    generator, generator_cfg = load_pretrained_generator(
        checkpoint_path,
        device=device,
        freeze=bool(cfg.freeze_generator),
    )
    # overwrite diffusion_batch_mul 
    generator.diffusion_batch_mul = int(cfg.get("diffusion_batch_mul", 15))

    image_size = int(generator_cfg["img_size"])
    patch_size = int(generator_cfg["patch_size"])
    img_chs = int(generator_cfg["img_chs"])
    dim_latent = int(generator_cfg["dim_latent"])
    num_patches = (image_size // patch_size) ** 2
    dim_patch = patch_size * patch_size * img_chs
    n_classes = int(generator_cfg["n_classes"])
    use_class_conditioning = bool(generator_cfg.get("use_class_conditioning", True))

    meta = {
        "num_patches": num_patches,
        "dim_patch": dim_patch,
        "patch_size": patch_size,
        "image_size": image_size,
        "n_classes": n_classes,
        "use_class_conditioning": use_class_conditioning,
    }

    dataloader = build_dataloader(
        cfg.data,
        image_size=image_size,
        img_channels=img_chs,
        batch_size=int(cfg.trainer.batch_size),
        num_workers=int(cfg.dataloader.num_workers),
    )

    # Pass the Hydra environment config directly to Environment. This keeps
    # the original config structure (with OmegaConf features) and avoids
    # constructing an ad-hoc SimpleNamespace which caused confusion.
    # If Environment needs explicit overrides, pass them as separate kwargs.
    env_config = cfg.env
    env = Environment(
        generator=generator,
        dataloader=dataloader,
        vae=None,
        config=env_config,
        device=device,
        patch_size=patch_size,
        image_size=image_size,
        )

    policy = instantiate(
        cfg.policy,
        N_patches=num_patches,
        dim_patch=dim_patch,
        n_classes=n_classes,
        use_class_conditioning=use_class_conditioning,
    ).to(device)

    optimiser = torch.optim.Adam(policy.parameters(), lr=float(cfg.ppo.lr))
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    checkpoint_cfg = getattr(cfg.trainer, "checkpoint", None)
    ckpt_manager = CheckpointManager(checkpoint_cfg)

    def build_payload(step: int) -> Dict[str, Any]:
        return {
            "step": step,
            "policy_state": policy.state_dict(),
            "optim_state": optimiser.state_dict(),
            "config": resolved_cfg,
        }

    last_metrics: Dict[str, Any] = {}
    last_step = 0
    log_interval = max(1, int(cfg.ppo.log_interval))

    qual_cfg = getattr(cfg, "qualitative", None)
    qual_enabled = bool(qual_cfg and qual_cfg.get("enabled", True))
    if qual_enabled:
        qual_interval = max(1, int(qual_cfg.get("interval", log_interval)))
        qual_num = max(1, int(qual_cfg.get("num_samples", 1)))
        qual_mode = str(qual_cfg.get("sample_mode", "greedy"))
        qual_fps = float(qual_cfg.get("fps", 4.0))
        qual_dir = Path(to_absolute_path(str(qual_cfg.get("dir", Path(cfg.run.output_dir) / "qualitative"))))
        qual_dir.mkdir(parents=True, exist_ok=True)
    else:
        qual_interval = 0
        qual_num = 0
        qual_mode = "greedy"
        qual_fps = 4.0
        qual_dir = None

    for update_idx in range(1, int(cfg.ppo.total_updates) + 1):
        start_time = time.perf_counter()
        with torch.no_grad():
            trajectory = collect_episode(env, policy, device)
        collection_time = time.perf_counter() - start_time

        rewards = trajectory["rewards"]
        values = trajectory["values"]
        dones = trajectory["dones"]

        advantages, returns = compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            gamma=float(cfg.ppo.gamma),
            gae_lambda=float(cfg.ppo.gae_lambda),
        )

        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        # measure ppo update time
        start_time = time.perf_counter()
        stats = ppo_update(policy, optimiser, trajectory, advantages, returns, cfg.ppo, dim_patch)
        update_time = time.perf_counter() - start_time

        episode_reward = rewards.sum(dim=0).mean().item()
        metrics = {
            "reward": episode_reward,
            "policy_loss": stats["policy_loss"],
            "value_loss": stats["value_loss"],
            "entropy": stats["entropy"],
            "approx_kl": stats["approx_kl"],
            "clipfrac": stats["clipfrac"],
            "collection_time": collection_time,
            "update_time": update_time,
        }
        if ckpt_manager.enabled:
            ckpt_manager.save_step(update_idx, lambda step=update_idx: build_payload(step), metrics)

        if update_idx % log_interval == 0 or update_idx == 1:
            print(
                f"[Update {update_idx:05d}] "
                f"reward: {episode_reward:.4f} "
                f"policy_loss: {stats['policy_loss']:.4f} "
                f"value_loss: {stats['value_loss']:.4f} "
                f"entropy: {stats['entropy']:.4f} "
                f"collection_time: {collection_time:.3f}s"
                f" update_time: {update_time:.3f}s"
            )
        if qual_enabled and (update_idx % qual_interval == 0 or update_idx == 1):
            render_conditions = trajectory.get("conditions")
            if render_conditions is None:
                print(f"[Qualitative] Skipping rollout at update {update_idx}: no class labels available.")
            else:
                render_labels = render_conditions[0][:qual_num].cpu()
                try:
                    images_render, frame_stack = render_policy_rollout(
                        policy,
                        generator,
                        render_labels,
                        meta,
                        sample_mode=qual_mode,
                    )
                    if frame_stack is not None and qual_dir is not None:
                        for sample_idx in range(min(qual_num, frame_stack.shape[1])):
                            frames = frame_stack[:, sample_idx]
                            gif_path = qual_dir / f"update_{update_idx:05d}_sample_{sample_idx:02d}.gif"
                            save_animation(frames, gif_path, fps=qual_fps)
                        png_path = qual_dir / f"update_{update_idx:05d}_grid.png"
                        save_image(
                            images_render,
                            png_path,
                            nrow=min(images_render.shape[0], qual_num),
                            normalize=True,
                            value_range=(0, 1),
                        )
                except Exception as err:  # noqa: BLE001
                    print(f"[Qualitative] Failed to render rollout at update {update_idx}: {err}")
        last_metrics = metrics
        last_step = update_idx

    if ckpt_manager.enabled and last_step > 0:
        ckpt_manager.save_final(last_step, lambda step=last_step: build_payload(step), last_metrics)

    if cfg.save_policy is not None and last_step > 0:
        policy_path = Path(to_absolute_path(str(cfg.save_policy)))
        normalized_metrics = _normalize_metrics(last_metrics)
        if ckpt_manager.enabled:
            ckpt_manager.save_to_path(policy_path, lambda step=last_step: build_payload(step), normalized_metrics)
        else:
            payload = build_payload(last_step)
            payload["metrics"] = normalized_metrics
            policy_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, policy_path)
        print(f"[Checkpoint] Saved policy to {policy_path}")


if __name__ == "__main__":
    main()
