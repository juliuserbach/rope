"""
Hydra-driven training entry point for the pointer-based policy using PPO.

Run example:
    python train_policy.py generator_checkpoint=/path/to/checkpoint.pt freeze_generator=true
"""

from __future__ import annotations

import time
import math
from pathlib import Path
from typing import Any, Dict, Iterator, List, Tuple, Optional, Callable

import hydra
from hydra.utils import get_class, instantiate, to_absolute_path
from omegaconf import DictConfig, OmegaConf

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image
import wandb

from src.combined_generator import CombinedGenerator
from src.decoder_generator import ArbitraryOrderDecoder, ArbitraryOrderGenerator
from src.env import Environment
from src.policy import PointerPlanner
from src.visualization import save_attention_heatmap
from src.logging_utils import log_gradients_to_wandb
from src.utils import decode, fill_sudoku_patches
from src.vae import AutoencoderKL
from src import fid_eval, mnist_sudoku_evaluation

WandbRun = Any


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
    split: str = "train",
) -> DataLoader:
    """
    Build a dataloader either by instantiating the structured Hydra config
    (preferred) or by falling back to the legacy root/transform path.
    """
    split_cfg = OmegaConf.select(data_cfg, split, default=None)
    if isinstance(split_cfg, DictConfig) and "dataset" in split_cfg:
        dataset = instantiate(split_cfg.dataset)
        loader_cfg = getattr(split_cfg, "loader", None)
        loader_kwargs = OmegaConf.to_container(loader_cfg, resolve=True) if loader_cfg is not None else {}
        if not isinstance(loader_kwargs, dict):
            raise TypeError(f"cfg.data.{split}.loader must resolve to a mapping.")

        collate_cfg = loader_kwargs.pop("collate_fn", None)
        if isinstance(collate_cfg, dict) and "_target_" in collate_cfg:
            collate_fn = instantiate(collate_cfg)
        else:
            collate_fn = collate_cfg
        if collate_fn is not None:
            loader_kwargs["collate_fn"] = collate_fn

        loader_kwargs.setdefault("batch_size", batch_size)
        loader_kwargs.setdefault("shuffle", True)
        loader_kwargs.setdefault("drop_last", True)
        loader_kwargs.setdefault("num_workers", num_workers)
        loader_kwargs.setdefault("pin_memory", torch.cuda.is_available())
        return DataLoader(dataset, **loader_kwargs)

    # Legacy fallback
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
    root_attr = "root" if hasattr(data_cfg, "root") else "data_root"
    root_value = getattr(data_cfg, root_attr, None)
    if root_value is None:
        raise ValueError("Legacy data configs must expose either 'root' or 'data_root'.")
    root_path = to_absolute_path(str(root_value))
    dataset_kwargs = {
        "train": True,
        "download": download_flag,
        "transform": transform,
    }
    try:
        dataset = dataset_cls(root=root_path, **dataset_kwargs)
    except TypeError:
        dataset = dataset_cls(data_root=root_path, **dataset_kwargs)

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


def explained_variance(y_true: Tensor, y_pred: Tensor) -> Tensor:
    """1 - var(y - y_pred) / var(y); returns 0 if var(y) == 0."""
    var_y = torch.var(y_true)
    if torch.isnan(var_y) or var_y < 1e-8:
        return torch.tensor(0.0, device=y_true.device, dtype=y_true.dtype)
    return 1.0 - torch.var(y_true - y_pred) / var_y


def sample_permutations(batch_size: int, num_patches: int, device: torch.device) -> torch.Tensor:
    """Return a batch of random patch permutations (B, N)."""
    return torch.argsort(torch.rand(batch_size, num_patches, device=device), dim=-1)


@torch.no_grad()
def evaluate_policy_metrics(
    policy: PointerPlanner,
    generator: ArbitraryOrderGenerator,
    *,
    eval_loader: Optional[DataLoader],
    metrics_cfg: Dict[str, Any],
    device: torch.device,
    num_eval_images: int,
    sample_batch_size: int,
    vae: Optional[AutoencoderKL],
    vae_scale_factor: float,
    sample_mode: str,
    real_dataset_path: Optional[str | Path],
    given_sudoku_numbers: Optional[list[Any]],
    online_encoding: bool,
    latent_mode: bool,
    image_size: int,
    patch_size: int,
    num_classes: Optional[int],
) -> Dict[str, float]:
    """
    Evaluate the current policy/generator pair for FID/IS/Sudoku accuracy.
    """
    if not metrics_cfg:
        return {}

    results: Dict[str, float] = {}
    want_fid = bool(metrics_cfg.get("fid"))
    want_is = bool(metrics_cfg.get("inception_score"))
    accuracy_ckpt = metrics_cfg.get("accuracy")
    real_dataset = metrics_cfg.get("real_dataset_path", None)
    if real_dataset_path is not None:
        real_dataset = real_dataset_path
    if isinstance(real_dataset, str):
        real_dataset = Path(real_dataset)

    sample_mode = sample_mode.lower().strip()
    greedy_sampling = sample_mode == "greedy"

    if want_fid or want_is:
        fid_metrics = fid_eval.evaluate_fid_combined(
            planner=policy,
            generator=generator,
            device=device,
            vae=vae if latent_mode else None,
            num_images=num_eval_images,
            batch_size=sample_batch_size,
            num_classes=num_classes if num_classes and num_classes > 0 else None,
            tmp_dir="fid_eval_tmp",
            sample_mode=sample_mode if sample_mode in {"sample", "greedy"} else "sample",
            real_dataset_path=real_dataset,
        )
        if want_fid:
            results["fid"] = fid_metrics.get("frechet_inception_distance", float("nan"))
        if want_is:
            results["inception_score_mean"] = fid_metrics.get("inception_score_mean", float("nan"))
            results["inception_score_std"] = fid_metrics.get("inception_score_std", float("nan"))

    if accuracy_ckpt and eval_loader is not None and given_sudoku_numbers:
        results["accuracy"] = {}
        for given_numbers in given_sudoku_numbers:
            evaluator = mnist_sudoku_evaluation.MNISTSudokuEvaluation(
                classifier_path=str(accuracy_ckpt),
                device=device,
            )
            combo = CombinedGenerator(planner=policy, generator=generator)
            was_policy_train = policy.training
            was_generator_train = generator.training
            policy.eval()
            generator.eval()

            processed = 0
            valid_scores: list[torch.Tensor] = []
            max_batches = max(1, math.ceil(num_eval_images / max(sample_batch_size, 1)))
            for batch_idx, batch in enumerate(eval_loader):
                if batch_idx >= max_batches or processed >= num_eval_images:
                    break
                images, labels = batch
                images = images.to(device=device, dtype=combo.dtype)
                batch_size = images.size(0)
                if batch_size == 0:
                    continue
                labels_tensor = None
                if labels is not None and hasattr(labels, "to"):
                    labels_tensor = labels.to(device=device, dtype=torch.long)
                if not isinstance(given_numbers, int):
                    given_numbers_value = int(
                        torch.randint(given_numbers[0], given_numbers[1] + 1, (1,), device=device).item()
                    )
                else:
                    given_numbers_value = given_numbers

                patch_source = images
                if online_encoding and vae is not None:
                    vae_device = next(vae.parameters()).device
                    vae_dtype = next(vae.parameters()).dtype
                    encoded = vae.encode(images.to(device=vae_device, dtype=vae_dtype)).sample()
                    patch_source = (encoded * vae_scale_factor).to(device=combo.device, dtype=combo.dtype)

                patch_tokens = combo.generator.patchify(patch_source.contiguous(), patch_size)
                num_patches = patch_tokens.size(1)
                perm = sample_permutations(batch_size, num_patches, device=device)

                prefilled: torch.Tensor | None = None
                prefill_counts = torch.zeros(batch_size, device=device, dtype=torch.long)
                if given_numbers is not None:
                    prefilled, perm, prefill_counts = fill_sudoku_patches(
                        patch_tokens=patch_tokens,
                        permuation=perm,
                        device=device,
                        given_patches=given_numbers_value,
                        img_size=image_size,
                        patch_size=patch_size,
                    )

                if not torch.all(prefill_counts == prefill_counts[0]):
                    raise ValueError("Prefill counts must be uniform across the batch.")
                count_int = int(prefill_counts[0].item())

                if count_int > 0:
                    if prefilled is None:
                        raise RuntimeError("Prefilled patches missing despite nonzero givens.")
                    history = prefilled[:, :count_int, :]
                    history_idx = perm[:, :count_int]
                    history_latent = combo.generator.to_latent(history)
                    mask = torch.ones(batch_size, num_patches, dtype=torch.bool, device=device)
                    batch_indices = torch.arange(batch_size, device=device).unsqueeze(1)
                    mask[batch_indices, history_idx] = False
                else:
                    history = patch_tokens.new_zeros(batch_size, 0, combo.dim_patch)
                    history_latent = history.new_zeros(batch_size, 0, combo.dim_latent)
                    history_idx = perm[:, :0]
                    mask = torch.ones(batch_size, num_patches, dtype=torch.bool, device=device)

                initial_state = (history, history_latent, history_idx, mask, labels_tensor)
                generated, _, _, _ = combo.sample(
                    batch_size=batch_size,
                    greedy=greedy_sampling,
                    initial_state=initial_state,
                )

                if latent_mode and vae is not None:
                    # keep decoder output in [0, 1] for the MNIST classifier
                    recon = decode(vae, generated, output_range="unit")
                else:
                    recon = generated.clamp(-1.0, 1.0)
                    recon = (recon + 1.0) * 0.5

                pred_digits = evaluator.classify_digits(recon)
                valid = evaluator.is_valid_sudoku(pred_digits).float()
                valid_scores.append(valid)
                processed += batch_size
                if processed >= num_eval_images:
                    break

            if valid_scores:
                accuracy = torch.cat(valid_scores, dim=0)[: num_eval_images].mean().item()
                results["accuracy"][str(given_numbers)] = accuracy

        if was_policy_train:
            policy.train()
        if was_generator_train:
            generator.train()
    elif accuracy_ckpt and eval_loader is None:
        print("[Eval] Accuracy metric requested but no evaluation dataloader is available; skipping.")

    return results


def _stack_padded_histories(
    histories: List[Tensor],
    history_indices: List[Tensor],
    *,
    dim_patch: int,
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor]:
    if not histories:
        empty_hist = torch.zeros(0, 0, 0, dim_patch, device=device)
        empty_idx = torch.zeros(0, 0, 0, dtype=torch.long, device=device)
        empty_mask = torch.zeros(0, 0, 0, dtype=torch.bool, device=device)
        return empty_hist, empty_idx, empty_mask

    T = len(histories)
    batch_size = histories[0].shape[0]
    max_len = max((hist.shape[1] for hist in histories), default=0)
    hist_dtype = histories[0].dtype

    history_tensor = torch.zeros(
        T,
        batch_size,
        max_len,
        dim_patch,
        device=device,
        dtype=hist_dtype,
    )
    history_idx_tensor = torch.full(
        (T, batch_size, max_len),
        -1,
        device=device,
        dtype=torch.long,
    )
    history_mask = torch.zeros(
        T,
        batch_size,
        max_len,
        device=device,
        dtype=torch.bool,
    )

    for t, (hist_t, idx_t) in enumerate(zip(histories, history_indices)):
        length = hist_t.shape[1]
        if length == 0:
            continue
        history_tensor[t, :, :length] = hist_t.to(device)
        history_idx_tensor[t, :, :length] = idx_t.to(device=device, dtype=torch.long)
        history_mask[t, :, :length] = True

    return history_tensor, history_idx_tensor, history_mask




def render_policy_rollout(
    policy: PointerPlanner,
    generator: ArbitraryOrderGenerator,
    labels: Tensor,
    *,
    sample_mode: str = "greedy",
    log_attention: bool = False,
    latent: bool = False,
    vae: Optional[AutoencoderKL] = None,
    vae_scale_factor: float = 1.0,
    online_encoding: bool = False,
    given_sudoku_numbers: Optional[int] = None,
    givens_batch: Optional[Tuple[Tensor, Optional[Tensor]]] = None,
) -> Tuple[Tensor, Optional[Tensor], Optional[Dict[str, Dict[str, Any]]]]:
    combo = CombinedGenerator(planner=policy, generator=generator)
    device = combo.device
    labels = labels.to(device=device, dtype=torch.long)
    batch_size = labels.shape[0]

    if latent and vae is None:
        raise ValueError("latent rollouts require a VAE for decoding visualizations.")

    was_policy_train = policy.training
    was_generator_train = generator.training
    policy.eval()
    generator.eval()

    def _convert_for_display(image_tensor: Tensor) -> Tensor:
        if latent:
            assert vae is not None
            return decode(vae, image_tensor, output_range="unit").clamp(0.0, 1.0)
        return image_tensor.clamp(0.0, 1.0)

    def _prepare_prefill_state() -> Tuple[
        Optional[Tuple[Tensor, Tensor, Tensor, Tensor, Optional[Tensor]]],
        Optional[Tensor],
    ]:
        if (
            given_sudoku_numbers is None
            or givens_batch is None
        ):
            return None, None
        givens_images, _ = givens_batch
        if givens_images is None:
            return None, None

        images_src = givens_images
        if images_src.size(0) < batch_size:
            repeats = math.ceil(batch_size / max(images_src.size(0), 1))
            images_src = images_src.repeat(repeats, 1, 1, 1)
        images_src = images_src[:batch_size]

        if online_encoding:
            if vae is None:
                raise ValueError("online encoding requires a VAE for givens prefill.")
            vae_device = next(vae.parameters()).device
            vae_dtype = next(vae.parameters()).dtype
            with torch.no_grad():
                encoded = vae.encode(images_src.to(device=vae_device, dtype=vae_dtype)).sample() * vae_scale_factor
            patch_source = encoded.to(device=device, dtype=combo.dtype)
        else:
            patch_source = images_src.to(device=device, dtype=combo.dtype)

        patch_tokens = combo.generator.patchify(
            patch_source.contiguous(),
            combo.patch_size,
        )
        permutation = sample_permutations(batch_size, combo.num_patches, device=device)
        prefilled, permutation, num_prefill = fill_sudoku_patches(
            patch_tokens=patch_tokens,
            permuation=permutation,
            device=device,
            given_patches=given_sudoku_numbers,
            img_size=combo.height,
            patch_size=combo.patch_size,
        )
        if isinstance(num_prefill, torch.Tensor):
            max_prefill = int(num_prefill.max().item())
            min_prefill = int(num_prefill.min().item())
            if max_prefill != min_prefill:
                raise ValueError("Non-uniform givens per batch are not supported in prefill state.")
            num_prefill = max_prefill
        if num_prefill <= 0:
            return None, None

        history = prefilled[:, :num_prefill, :]
        history_idx = permutation[:, :num_prefill]
        history_latent = combo.generator.to_latent(history)

        mask = torch.ones(batch_size, combo.num_patches, dtype=torch.bool, device=device)
        batch_idx = torch.arange(batch_size, device=device).unsqueeze(1)
        mask[batch_idx, history_idx] = False

        state = (history, history_latent, history_idx, mask, labels)
        canvas = torch.ones(
            batch_size,
            combo.num_patches,
            combo.dim_patch,
            device=device,
            dtype=combo.dtype,
        )
        canvas[batch_idx, history_idx] = history
        return state, canvas

    prefill_state, prefill_canvas = _prepare_prefill_state()

    with torch.no_grad():
        images, _, steps, attention_records = combo.sample(
            batch_size=batch_size,
            condition=labels,
            greedy=(sample_mode == "greedy"),
            return_state=False,
            record_steps=True,
            log_attention=log_attention,
            initial_state=prefill_state,
        )

    if was_policy_train:
        policy.train()
    if was_generator_train:
        generator.train()

    frame_stack: Optional[Tensor] = None
    if steps:
        if prefill_canvas is not None:
            generated_patches = prefill_canvas.clone()
        else:
            generated_patches = torch.ones(
                batch_size,
                combo.num_patches,
                combo.dim_patch,
                device=device,
                dtype=combo.dtype,
            ) * 0.5
        frames: List[Tensor] = []
        batch_indices = torch.arange(batch_size, device=device)
        for indices, patches, _ in steps:
            flat_idx = indices.squeeze(-1)
            generated_patches[batch_indices, flat_idx] = patches.squeeze(1)
            frame = combo.generator.unpatchify(
                generated_patches,
                combo.patch_size,
                combo.height,
                combo.width,
            )
            vis_frame = _convert_for_display(frame)
            frames.append(vis_frame.detach().cpu())
        if frames:
            frame_stack = torch.stack(frames, dim=0)

    images = _convert_for_display(images).detach().cpu()
    return images, frame_stack, attention_records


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


def setup_wandb(logging_cfg: Optional[DictConfig], resolved_cfg: Dict[str, Any]) -> Optional[WandbRun]:
    if logging_cfg is None:
        return None

    init_kwargs: Dict[str, Any] = {}
    for field in ("project", "entity", "mode", "group", "job_type", "name"):
        value = getattr(logging_cfg, field, None)
        if value:
            init_kwargs[field] = value
    tags = getattr(logging_cfg, "tags", None)
    if tags:
        init_kwargs["tags"] = list(tags)

    run = wandb.init(**init_kwargs)
    if run is not None:
        run.config.update(resolved_cfg, allow_val_change=True)
    return run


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
    given_ratio: float = 0.0,
) -> Dict[str, Any]:
    
    state = env.reset(given_ratio=given_ratio)
    batch_size = state["mask"].shape[0]
    initial_condition = state.get("condition")
    has_condition = initial_condition is not None
    done_mask = state.get("done_mask")
    if done_mask is None:
        done_mask = torch.zeros(batch_size, device=device, dtype=torch.bool)

    histories: List[Tensor] = []
    history_indices: List[Tensor] = []
    masks: List[Tensor] = []
    actions: List[Tensor] = []
    log_probs: List[Tensor] = []
    values: List[Tensor] = []
    rewards: List[Tensor] = []
    dones: List[Tensor] = []
    conditions: List[Tensor] = []
    diffusion_losses: List[Tensor] = []
    active_masks: List[Tensor] = []

    policy_cache = policy.init_kv_cache()
    start_t = int(given_ratio * env.seq_len)
    for t in range(start_t, env.seq_len):
        done_mask = state.get("done_mask")
        if done_mask is None:
            done_mask = torch.zeros(batch_size, device=device, dtype=torch.bool)
        if done_mask.all():
            break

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

        active_mask = ~done_mask
        active_masks.append(active_mask.detach())

        # Collect rollouts without tracking autograd to avoid storing large policy activations.
        with torch.no_grad():
            dist, value = policy(history, history_idx, mask, condition, cache=policy_cache)

        action = dist.sample()
        log_prob = dist.log_prob(action)
        if done_mask.any():
            action = torch.where(done_mask, torch.zeros_like(action), action)
            log_prob = torch.where(done_mask, torch.zeros_like(log_prob), log_prob)
            value = torch.where(done_mask, torch.zeros_like(value), value)

        next_state, reward, done, diffusion_loss = env.step(state, action, t)
        reward_tensor = reward.to(device, dtype=torch.float32)

        histories.append(history.detach())
        history_indices.append(history_idx.detach())
        masks.append(mask.detach())
        actions.append(action.detach())
        log_probs.append(log_prob.detach())
        values.append(value.detach())
        rewards.append(reward_tensor.detach())
        step_done_mask = next_state.get("done_mask")
        if step_done_mask is None:
            step_done_mask = torch.full((batch_size,), bool(done), device=device, dtype=torch.bool)
        dones.append(step_done_mask.detach())
        if has_condition and isinstance(condition, torch.Tensor):
            conditions.append(condition.detach())
        if diffusion_loss is not None:
            diffusion_losses.append(diffusion_loss)

        state = next_state
        if done or step_done_mask.all():
            break

    trajectory = {
        "histories": histories,
        "history_idx": history_indices,
        "masks": masks,
        "actions": torch.stack(actions),      # (T, B)
        "log_probs": torch.stack(log_probs),  # (T, B)
        "values": torch.stack(values),        # (T, B)
        "rewards": torch.stack(rewards),      # (T, B)
        "dones": torch.stack(dones),          # (T, B) per-sample termination mask
        "active": torch.stack(active_masks),  # (T, B) mask of samples active before the step
        "conditions": torch.stack(conditions) if has_condition else None,
        "diffusion_losses": diffusion_losses if diffusion_losses else None,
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

    mask_tensor = torch.stack(masks, dim=0).to(actions_flat.device)
    mask_flat = (mask_tensor > 0).reshape(total_steps, mask_tensor.shape[-1])
    history_tensor, history_idx_tensor, history_mask_tensor = _stack_padded_histories(
        histories,
        history_indices,
        dim_patch=dim_patch,
        device=actions_flat.device,
    )
    active_mask_tensor: Tensor = trajectory.get("active")
    if active_mask_tensor is None:
        active_flat = torch.ones_like(actions_flat, dtype=torch.bool)
    else:
        active_flat = active_mask_tensor.reshape(total_steps).to(actions_flat.device, dtype=torch.bool)
    active_indices = torch.nonzero(active_flat, as_tuple=False).squeeze(-1)
    total_active = active_indices.numel()
    if total_active == 0:
        return stats

    # restrict to active transitions (samples that were alive before the step)
    actions_flat = actions_flat[active_indices]
    old_log_flat = old_log_flat[active_indices]
    adv_flat = adv_flat[active_indices]
    ret_flat = ret_flat[active_indices]
    value_flat = value_flat[active_indices]
    if has_condition and condition_flat is not None:
        condition_flat = condition_flat[active_indices]
    mask_flat = mask_flat[active_indices]

    # map active indices back to (t, b)
    active_t = active_indices // batch_size
    active_b = active_indices % batch_size

    mb_size = int(ppo_cfg.minibatch_size)
    clip_coef = float(ppo_cfg.clip_coef)
    vf_clip_coef = getattr(ppo_cfg, "vf_clip_coef", clip_coef)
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
        permutation = torch.randperm(total_active, device=actions_flat.device)
        for start in range(0, total_active, mb_size):
            mb_idx = permutation[start : start + mb_size]
            if mb_idx.numel() == 0:
                continue

            t_indices = active_t[mb_idx]
            b_indices = active_b[mb_idx]

            history_batch = history_tensor[t_indices, b_indices]
            history_idx_batch = history_idx_tensor[t_indices, b_indices]
            history_mask_batch = history_mask_tensor[t_indices, b_indices]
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
    generator.diffusion_batch_mul = cfg.model.diffusion_batch_mul
    if not cfg.freeze_generator:
        generator.train()

    image_size = int(generator_cfg["img_size"])
    patch_size = int(generator_cfg["patch_size"])
    img_chs = int(generator_cfg["img_chs"])
    dim_latent = int(generator_cfg["dim_latent"])
    num_patches = (image_size // patch_size) ** 2
    dim_patch = patch_size * patch_size * img_chs
    n_classes = int(generator_cfg["n_classes"])
    use_class_conditioning = bool(generator_cfg.get("use_class_conditioning", True))

    grid_side = int(math.isqrt(num_patches))
    log_attention_heatmaps = bool(getattr(cfg.trainer, "log_attention_heatmaps", False))
    latent_mode = bool(getattr(cfg.env, "latent", False))
    online_encoding = bool(getattr(cfg.trainer, "online_encoding", False))

    dataloader = build_dataloader(
        cfg.data,
        image_size=image_size,
        img_channels=img_chs,
        batch_size=int(cfg.trainer.batch_size),
        num_workers=int(cfg.dataloader.num_workers),
    )
    given_sudoku_numbers = getattr(cfg.data, "given_numbers", None)
    given_sudoku_numbers = OmegaConf.to_object(given_sudoku_numbers)
    qual_data_iter: Optional[Iterator[Any]] = None
    eval_metrics_cfg = getattr(cfg.trainer, "eval_metrics", None)
    eval_metrics: Dict[str, Any] = {}
    if eval_metrics_cfg is not None:
        metrics_dict = OmegaConf.to_container(eval_metrics_cfg, resolve=True)
        if isinstance(metrics_dict, dict):
            eval_metrics = metrics_dict
    eval_loader: Optional[DataLoader] = None
    if eval_metrics.get("accuracy"):
        try:
            eval_loader = build_dataloader(
                cfg.data,
                image_size=image_size,
                img_channels=img_chs,
                batch_size=int(cfg.trainer.batch_size),
                num_workers=int(cfg.dataloader.num_workers),
                split="val",
            )
        except Exception as exc:  # pragma: no cover - fallback is informational
            print(f"[Eval] Failed to build validation dataloader: {exc}")
            eval_loader = None

    def next_givens_batch(num_items: int) -> Optional[Tuple[Tensor, Optional[Tensor]]]:
        nonlocal qual_data_iter
        if given_sudoku_numbers is None:
            return None
        if qual_data_iter is None:
            qual_data_iter = iter(dataloader)
        try:
            batch = next(qual_data_iter)
        except StopIteration:
            qual_data_iter = iter(dataloader)
            batch = next(qual_data_iter)
        images, cond = batch
        images = images[:num_items].clone()
        if cond is not None and hasattr(cond, "clone"):
            cond = cond[:num_items].clone()
        return images, cond
    vae_cfg = cfg.vae
    vae = None
    vae_scale_factor = 1.0
    if vae_cfg.enabled:
        vae_cfg_dict = OmegaConf.to_container(vae_cfg, resolve=True)
        if not isinstance(vae_cfg_dict, dict):
            raise TypeError("cfg.vae must resolve to a mapping when enabled.")
        vae_cfg_dict = dict(vae_cfg_dict)
        vae_cfg_dict.pop("enabled", None)
        vae = instantiate(OmegaConf.create(vae_cfg_dict))
        if not isinstance(vae, torch.nn.Module):
            raise TypeError("Instantiated VAE is not a torch.nn.Module.")
        vae.to(device)
        vae.eval()
        for param in vae.parameters():
            param.requires_grad_(False)
        vae_scale_factor = vae.scale_factor
    # Pass the Hydra environment config directly to Environment. This keeps
    # the original config structure (with OmegaConf features) and avoids
    # constructing an ad-hoc SimpleNamespace which caused confusion.
    # If Environment needs explicit overrides, pass them as separate kwargs.
    env_config = cfg.env
    env = Environment(
        generator=generator,
        dataloader=dataloader,
        vae=vae,
        config=env_config,
        device=device,
        patch_size=patch_size,
        image_size=image_size,
        online_encode=online_encoding,
        )

    policy = instantiate(
        cfg.policy,
        N_patches=num_patches,
        dim_patch=dim_patch,
        n_classes=n_classes,
        use_class_conditioning=use_class_conditioning,
    ).to(device)

    if bool(getattr(cfg.trainer, "compile_policy", False)):
        if hasattr(torch, "compile"):
            policy = torch.compile(policy)
        else:
            print("[Warning] torch.compile is unavailable; skipping policy compilation.")

    optimiser = torch.optim.Adam(policy.parameters(), lr=float(cfg.ppo.lr))
    if not cfg.freeze_generator:
        optimiser_generator = torch.optim.AdamW(
            generator.parameters(),
            lr=float(cfg.optim.lr),
            weight_decay=float(cfg.optim.weight_decay),
            betas=cfg.optim.betas,
        )
    else:
        optimiser_generator = None
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)
    wandb_run = setup_wandb(getattr(cfg, "logging", None), resolved_cfg)
    checkpoint_cfg = getattr(cfg.trainer, "checkpoint", None)
    ckpt_manager = CheckpointManager(checkpoint_cfg)

    def build_payload(step: int) -> Dict[str, Any]:
        payload = {
            "step": step,
            "policy_state": policy.state_dict(),
            "optim_state": optimiser.state_dict(),
            "config": resolved_cfg,
        }
        if optimiser_generator is not None:
            payload["generator_state"] = generator.state_dict()
            payload["optim_state_generator"] = optimiser_generator.state_dict()
        return payload

    last_metrics: Dict[str, Any] = {}
    last_step = 0
    resume_step = 0
    load_path_cfg = checkpoint_cfg.get("load_path") if checkpoint_cfg else None
    load_strict = bool(checkpoint_cfg.get("load_strict", True)) if checkpoint_cfg else True
    if load_path_cfg:
        load_path = Path(to_absolute_path(str(load_path_cfg))).expanduser()
        if load_path.is_file():
            payload = torch.load(load_path, map_location=device)
            if "policy_state" not in payload:
                raise ValueError(f"Checkpoint at {load_path} is missing 'policy_state'.")
            policy.load_state_dict(payload["policy_state"], strict=load_strict)

            optim_state = payload.get("optim_state")
            if optim_state:
                try:
                    optimiser.load_state_dict(optim_state)
                except Exception as exc:  # pragma: no cover - warn only
                    print(f"[Checkpoint] Failed to load policy optimiser state: {exc}")

            if not cfg.freeze_generator:
                if "generator_state" in payload:
                    generator.load_state_dict(payload["generator_state"], strict=load_strict)
                if optimiser_generator is not None and "optim_state_generator" in payload:
                    try:
                        optimiser_generator.load_state_dict(payload["optim_state_generator"])
                    except Exception as exc:  # pragma: no cover - warn only
                        print(f"[Checkpoint] Failed to load generator optimiser state: {exc}")

            resume_step = int(payload.get("step", 0))
            last_metrics = payload.get("metrics", {}) or {}
            last_step = resume_step
            print(f"[Checkpoint] Resumed training from {load_path} at step {resume_step}.")
        else:
            print(f"[Checkpoint] Specified load_path does not exist: {load_path}")

    total_updates = int(cfg.ppo.total_updates)
    start_update = resume_step + 1
    if start_update > total_updates:
        print(f"[Checkpoint] Resume step {resume_step} exceeds total_updates {total_updates}; nothing to do.")
        return

    log_interval = max(1, int(cfg.ppo.log_interval))
    eval_interval_cfg = int(getattr(cfg.trainer, "eval_interval", 0))
    eval_interval = max(1, eval_interval_cfg) if eval_interval_cfg > 0 else 0
    if not eval_metrics:
        eval_interval = 0
    eval_sample_mode = str(getattr(cfg.trainer, "eval_sample_mode", "greedy"))
    eval_batch_size = int(getattr(cfg.trainer, "eval_batch_size", cfg.trainer.batch_size))
    eval_num_images = int(getattr(cfg.trainer, "num_fid_eval_images", eval_batch_size))
    real_dataset_path = getattr(cfg.trainer, "real_dataset_path", None)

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

    grad_logging_cfg = getattr(cfg.trainer, "gradient_logging", None)
    default_grad_interval = max(1, int(getattr(cfg.ppo, "log_interval", 1)))
    log_gradients_enabled = False
    grad_log_prefix = "gradients/policy"
    grad_log_histograms = True
    grad_max_histograms = 4
    grad_log_interval = default_grad_interval
    grad_log_per_parameter = False
    grad_log_per_layer = True
    grad_layer_keywords: Optional[List[str]] = None
    if grad_logging_cfg is not None:
        log_gradients_enabled = bool(grad_logging_cfg.get("enabled", False))
        grad_log_prefix = str(grad_logging_cfg.get("prefix", grad_log_prefix))
        grad_log_histograms = bool(grad_logging_cfg.get("log_histograms", grad_log_histograms))
        grad_max_histograms = int(grad_logging_cfg.get("max_histograms", grad_max_histograms))
        grad_log_interval = max(1, int(grad_logging_cfg.get("interval", grad_log_interval)))
        grad_log_per_parameter = bool(grad_logging_cfg.get("per_parameter", grad_log_per_parameter))
        grad_log_per_layer = bool(grad_logging_cfg.get("per_layer", grad_log_per_layer))
        keywords_value = grad_logging_cfg.get("layer_keywords", None)
        if keywords_value is not None:
            if isinstance(keywords_value, (list, tuple)):
                grad_layer_keywords = [str(item) for item in keywords_value]
            else:
                grad_layer_keywords = [str(keywords_value)]

    running_return_mean: Optional[float] = None
    running_return_momentum = 0.1

    for update_idx in range(start_update, total_updates + 1):
        tic = torch.cuda.Event(enable_timing=True)
        toc = torch.cuda.Event(enable_timing=True)
        tic.record()
        given_ratio =  0.5 #(cfg.ppo.total_updates - update_idx) / cfg.ppo.total_updates * 0.65
        if cfg.freeze_generator:
            with torch.no_grad():
                trajectory = collect_episode(env, policy, device, given_ratio)
        else:
            trajectory = collect_episode(env, policy, device, given_ratio)
        toc.record()
        torch.cuda.synchronize()
        collection_time = tic.elapsed_time(toc) / 1000.0  # convert
        print(f"[Timing] Episode collection took {collection_time:.3f}s")

        rewards = trajectory["rewards"]
        values = trajectory["values"]
        dones = trajectory["dones"]
        tic.record()
        advantages, returns = compute_gae(
            rewards=rewards,
            values=values,
            dones=dones,
            gamma=float(cfg.ppo.gamma),
            gae_lambda=float(cfg.ppo.gae_lambda),
        )
        toc.record()
        torch.cuda.synchronize()
        gae_time = tic.elapsed_time(toc) / 1000.0
        print(f"[Timing] GAE computation took {gae_time:.3f}s")
        adv_mean_raw = advantages.mean()
        adv_std_raw = advantages.std(unbiased=False)
        advantages = (advantages - adv_mean_raw) / (adv_std_raw + 1e-8)
        adv_mean_norm = advantages.mean()
        adv_std_norm = advantages.std(unbiased=False)
        value_explained_var = explained_variance(returns.detach(), values.detach())
        per_step_reward_var = rewards.var(dim=1).mean()
        per_step_reward_var_max = rewards.var(dim=1).max()
        # Track EMA of episode return (sum over time) rather than mean over all steps.
        episode_return = rewards.sum(dim=0).mean().item()
        if running_return_mean is None:
            running_return_mean = episode_return
        else:
            running_return_mean = (
                running_return_mean * (1.0 - running_return_momentum)
                + episode_return * running_return_momentum
            )
        # measure ppo update time
        tic.record()
        stats = ppo_update(policy, optimiser, trajectory, advantages, returns, cfg.ppo, dim_patch)
        toc.record()
        torch.cuda.synchronize()
        update_time = tic.elapsed_time(toc) / 1000.0
        print(f"[Timing] PPO update took {update_time:.3f}s")

        generator_loss_value: Optional[float] = None
        if optimiser_generator is not None:
            diffusion_losses = trajectory.get("diffusion_losses")
            if diffusion_losses:
                generator_loss = torch.stack(diffusion_losses).mean()
                optimiser_generator.zero_grad()
                generator_loss.backward()
                optimiser_generator.step()
                generator_loss_value = generator_loss.detach().item()

        if log_gradients_enabled and (update_idx % grad_log_interval == 0):
            log_gradients_to_wandb(
                policy,
                wandb_run,
                step=update_idx,
                prefix=grad_log_prefix,
                log_histograms=grad_log_histograms,
                max_histograms=grad_max_histograms,
                per_parameter=grad_log_per_parameter,
                per_layer=grad_log_per_layer,
                layer_keywords=grad_layer_keywords,
            )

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
            "adv_mean_raw": float(adv_mean_raw.detach().item()),
            "adv_std_raw": float(adv_std_raw.detach().item()),
            "adv_mean_norm": float(adv_mean_norm.detach().item()),
            "adv_std_norm": float(adv_std_norm.detach().item()),
            "explained_variance": float(value_explained_var.detach().item()),
            "reward_var_per_step_mean": float(per_step_reward_var.detach().item()),
            "reward_var_per_step_max": float(per_step_reward_var_max.detach().item()),
            "running_return_mean": float(running_return_mean),
        }
        if generator_loss_value is not None:
            metrics["generator_loss"] = generator_loss_value
        eval_results: Dict[str, float] = {}
        if eval_interval > 0 and (update_idx % eval_interval == 0):
            current_given_cells = int(num_patches * given_ratio)
            filtered_givens: list[Any] = []
            if given_sudoku_numbers:
                if current_given_cells <= 0:
                    filtered_givens = list(given_sudoku_numbers)
                else:
                    filtered_givens = list(
                        filter(
                            lambda spec: isinstance(spec, int)
                            and spec > current_given_cells
                            or isinstance(spec, (list, tuple))
                            and len(spec) == 2
                            and int(spec[0]) > current_given_cells,
                            given_sudoku_numbers,
                        )
                    )

            eval_results = evaluate_policy_metrics(
                policy,
                generator,
                eval_loader=eval_loader,
                metrics_cfg=eval_metrics,
                device=device,
                num_eval_images=eval_num_images,
                sample_batch_size=eval_batch_size,
                vae=vae,
                vae_scale_factor=vae_scale_factor,
                sample_mode=eval_sample_mode,
                real_dataset_path=real_dataset_path,
                given_sudoku_numbers=filtered_givens,
                online_encoding=online_encoding,
                latent_mode=latent_mode,
                image_size=image_size,
                patch_size=patch_size,
                num_classes=n_classes,
            )
            metrics.update(eval_results)
        if wandb_run is not None:
            wandb_metrics = {
                "train/reward": episode_reward,
                "train/policy_loss": stats["policy_loss"],
                "train/value_loss": stats["value_loss"],
                "train/entropy": stats["entropy"],
                "train/approx_kl": stats["approx_kl"],
                "train/clipfrac": stats["clipfrac"],
                "train/given_ratio": given_ratio,
                "timing/collection_time": collection_time,
                "timing/update_time": update_time,
                "diagnostics/adv_mean_raw": float(adv_mean_raw.detach().item()),
                "diagnostics/adv_std_raw": float(adv_std_raw.detach().item()),
                "diagnostics/adv_mean_norm": float(adv_mean_norm.detach().item()),
                "diagnostics/adv_std_norm": float(adv_std_norm.detach().item()),
                "diagnostics/explained_variance": float(value_explained_var.detach().item()),
                "diagnostics/reward_var_per_step_mean": float(per_step_reward_var.detach().item()),
                "diagnostics/reward_var_per_step_max": float(per_step_reward_var_max.detach().item()),
                "diagnostics/running_return_mean": float(running_return_mean),
            }
            if generator_loss_value is not None:
                wandb_metrics["train/generator_loss"] = generator_loss_value
            wandb_run.log(wandb_metrics, step=update_idx)
            if eval_results:
                wandb_run.log({f"eval/{key}": value for key, value in eval_results.items()}, step=update_idx)
        if ckpt_manager.enabled:
            ckpt_manager.save_step(update_idx, lambda step=update_idx: build_payload(step), metrics)

        if update_idx % log_interval == 0 or update_idx == 1:
            gen_loss_str = f" generator_loss: {generator_loss_value:.4f}" if generator_loss_value is not None else ""
            print(
                f"[Update {update_idx:05d}] "
                f"reward: {episode_reward:.4f} "
                f"policy_loss: {stats['policy_loss']:.4f} "
                f"value_loss: {stats['value_loss']:.4f} "
                f"entropy: {stats['entropy']:.4f} "
                f"collection_time: {collection_time:.3f}s"
                f" update_time: {update_time:.3f}s"
                f"{gen_loss_str}"
            )
        if qual_enabled and (update_idx % qual_interval == 0):
                render_conditions = trajectory.get("conditions")
                if render_conditions is None:
                    print(f"[Qualitative] Skipping rollout at update {update_idx}: no class labels available.")
                else:
                    render_labels = render_conditions[0][:qual_num].cpu()
                    givens_batch = next_givens_batch(qual_num)
                    images_render, frame_stack, attention_records = render_policy_rollout(
                        policy,
                        generator,
                        render_labels,
                        sample_mode=qual_mode,
                        log_attention=log_attention_heatmaps,
                        latent=latent_mode,
                        vae=vae,
                        vae_scale_factor=vae_scale_factor,
                        online_encoding=online_encoding,
                        given_sudoku_numbers=35,
                        givens_batch=givens_batch,
                    )
                    if frame_stack is not None and qual_dir is not None:
                        for sample_idx in range(min(qual_num, frame_stack.shape[1])):
                            frames = frame_stack[:, sample_idx]
                            gif_path = qual_dir / f"update_{update_idx:05d}_sample_{sample_idx:02d}.gif"
                            save_animation(frames, gif_path, qual_fps)
                            if wandb_run is not None and sample_idx == 0:
                                wandb_run.log(
                                    {
                                        "qualitative/animation": wandb.Video(
                                            str(gif_path),
                                            format="gif",
                                        )
                                    },
                                    step=update_idx,
                                )
                        png_path = qual_dir / f"update_{update_idx:05d}_grid.png"
                        save_image(
                            images_render,
                            png_path,
                            nrow=min(images_render.shape[0], qual_num),
                            normalize=True,
                            value_range=(0, 1),
                        )
                        if wandb_run is not None:
                            wandb_run.log(
                                {"qualitative/grid": wandb.Image(str(png_path))},
                                step=update_idx,
                            )
                        if log_attention_heatmaps and attention_records:
                            attn_dir = qual_dir / "attention" / f"update_{update_idx:05d}"
                            attn_dir.mkdir(parents=True, exist_ok=True)
                            for source, record in attention_records.items():
                                heatmaps = record.get("heatmaps") or []
                                query_indices = record.get("query_indices")
                                valid_mask = record.get("valid_mask", None)
                                title_prefix = record.get("title_prefix", source.title())
                                max_samples = min(len(heatmaps), qual_num)
                                for sample_idx in range(max_samples):
                                    if valid_mask is not None and sample_idx < len(valid_mask):
                                        if not bool(valid_mask[sample_idx].item()):
                                            continue
                                    heatmap = heatmaps[sample_idx]
                                    query_idx_val = None
                                    if query_indices is not None and sample_idx < len(query_indices):
                                        query_idx_val = int(query_indices[sample_idx].item())
                                    rowinfo = ""
                                    if query_idx_val is not None:
                                        row = query_idx_val // grid_side
                                        col = query_idx_val % grid_side
                                        rowinfo = f" | patch {query_idx_val} ({row}, {col})"
                                    title = f"{title_prefix} | sample {sample_idx:02d}{rowinfo}"
                                    heatmap_path = attn_dir / f"{source}_sample_{sample_idx:02d}.png"
                                    save_attention_heatmap(
                                        heatmap,
                                        heatmap_path,
                                        title,
                                        grid_side=grid_side,
                                        query_idx=query_idx_val,
                                    )
                                    if wandb_run is not None and sample_idx == 0:
                                        wandb_run.log(
                                            {f"attention/{source}": wandb.Image(str(heatmap_path), caption=title)},
                                            step=update_idx,
                                        )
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

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
