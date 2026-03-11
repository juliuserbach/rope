from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import Tensor, nn

from src.diffusion_loss import FlowMatchLoss, MeanFlowLoss


class MARHeadAdapter:
    """Small facade to normalize loss/sampling APIs across MAR head variants."""

    def __init__(self, module: nn.Module) -> None:
        self.module = module

    def loss(
        self,
        *,
        target: Tensor,
        z: Tensor,
        deterministic: bool = False,
        loss_weight: Tensor | None = None,
        reduction: str = "mean",
        **kwargs,
    ) -> Tensor:
        raise NotImplementedError

    def sample(self, *, z: Tensor, cfg: float = 1.0, temperature: float = 1.0) -> Tensor:
        raise NotImplementedError

    def sample_with_log_prob(self, **kwargs):
        raise NotImplementedError

    def sample_with_log_prob_compiled(self, **kwargs):
        # Fallback path for heads that do not expose a compiled variant.
        return self.sample_with_log_prob(**kwargs)

    def log_prob(self, **kwargs):
        raise NotImplementedError

    def log_prob_compiled(self, **kwargs):
        # Fallback path for heads that do not expose a compiled variant.
        return self.log_prob(**kwargs)


class DiffLossHeadAdapter(MARHeadAdapter):
    """Adapter for external MAR DiffLoss."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__(module)

    def _per_token_loss(self, *, target: Tensor, z: Tensor) -> Tensor:
        losses = []
        for idx in range(target.shape[0]):
            token_loss = self.module(target=target[idx : idx + 1], z=z[idx : idx + 1], mask=None)
            losses.append(token_loss)
        return torch.stack(losses, dim=0)

    def loss(
        self,
        *,
        target: Tensor,
        z: Tensor,
        deterministic: bool = False,
        loss_weight: Tensor | None = None,
        reduction: str = "mean",
        **kwargs,
    ) -> Tensor:
        del deterministic
        del kwargs
        if reduction not in {"mean", "none"}:
            raise ValueError(f"Unsupported reduction: {reduction}")

        if reduction == "mean" and loss_weight is None:
            return self.module(target=target, z=z, mask=None)

        loss = self._per_token_loss(target=target, z=z)
        if loss_weight is not None:
            loss = loss * loss_weight
            if reduction == "mean":
                return loss.sum() / loss_weight.sum().clamp_min(1.0)
            return loss

        if reduction == "mean":
            return loss.mean()
        return loss

    def sample(self, *, z: Tensor, cfg: float = 1.0, temperature: float = 1.0) -> Tensor:
        return self.module.sample(z=z, cfg=cfg, temperature=temperature)

    def sample_with_log_prob(self, **kwargs):
        return self.module.sample_with_log_prob(**kwargs)

    def log_prob(self, **kwargs):
        return self.module.log_prob(**kwargs)


class FlowMatchHeadAdapter(MARHeadAdapter):
    """Adapter for internal FlowMatchLoss."""

    def __init__(self, module: FlowMatchLoss) -> None:
        super().__init__(module)

    def loss(
        self,
        *,
        target: Tensor,
        z: Tensor,
        deterministic: bool = False,
        loss_weight: Tensor | None = None,
        reduction: str = "mean",
        **kwargs,
    ) -> Tensor:
        return self.module(
            target=target,
            z=z,
            loss_weight=loss_weight,
            deterministic=deterministic,
            reduction=reduction,
            **kwargs,
        )

    def sample(self, *, z: Tensor, cfg: float = 1.0, temperature: float = 1.0) -> Tensor:
        del temperature
        return self.module.sample(z=z, cfg=cfg)

    def sample_with_log_prob(self, **kwargs):
        return self.module.sample_with_log_prob(**kwargs)

    def sample_with_log_prob_compiled(self, **kwargs):
        return self.module.sample_with_log_prob_compiled(**kwargs)

    def log_prob(self, **kwargs):
        return self.module.log_prob(**kwargs)

    def log_prob_compiled(self, **kwargs):
        return self.module.log_prob_compiled(**kwargs)


@dataclass(frozen=True)
class MARHeadBundle:
    head_type: str
    module: nn.Module
    adapter: MARHeadAdapter


def normalize_mar_head_cfg(head_cfg: Any) -> dict[str, Any]:
    if head_cfg is None:
        return {}
    if isinstance(head_cfg, Mapping):
        return dict(head_cfg)

    # Optional OmegaConf support for Hydra DictConfig values.
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(head_cfg):
            resolved = OmegaConf.to_container(head_cfg, resolve=True)
            if isinstance(resolved, Mapping):
                return dict(resolved)
    except Exception:
        pass

    raise TypeError("MAR head config must be a mapping or OmegaConf mapping.")


def _as_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def build_mar_head(
    *,
    mar: nn.Module,
    head_cfg: Any,
    target_channels: int,
    z_channels: int,
    legacy_diffloss_d: int,
    legacy_diffloss_w: int,
    legacy_num_sampling_steps: int,
    grad_checkpointing: bool,
) -> MARHeadBundle:
    cfg = normalize_mar_head_cfg(head_cfg)
    head_type = str(cfg.get("type", "diffloss")).strip().lower()

    if head_type == "diffloss":
        diffloss = getattr(mar, "diffloss", None)
        if not isinstance(diffloss, nn.Module):
            raise ValueError("MAR backbone is missing a valid `diffloss` module.")
        return MARHeadBundle(
            head_type="diffloss",
            module=diffloss,
            adapter=DiffLossHeadAdapter(diffloss),
        )

    if head_type == "flowmatch":
        logit_cfg = _as_dict(cfg.get("logit_sampling", None))
        uncertainty_cfg = _as_dict(cfg.get("uncertainty_head", None))
        module = FlowMatchLoss(
            target_channels=int(target_channels),
            z_channels=int(z_channels),
            depth=int(cfg.get("depth", legacy_diffloss_d)),
            width=int(cfg.get("width", legacy_diffloss_w)),
            num_sampling_steps=int(cfg.get("num_sampling_steps", legacy_num_sampling_steps)),
            grad_checkpointing=bool(cfg.get("grad_checkpointing", grad_checkpointing)),
            logit_sampling=bool(logit_cfg.get("enabled", False)),
            logit_mean=float(logit_cfg.get("mean", 0.0)),
            logit_std=float(logit_cfg.get("std", 1.0)),
            predict_uncertainty=bool(uncertainty_cfg.get("enabled", False)),
            uncertainty_logvar_min=float(uncertainty_cfg.get("logvar_min", -7.0)),
            uncertainty_logvar_max=float(uncertainty_cfg.get("logvar_max", 7.0)),
            output_space=str(cfg.get("output_space", "v")),
        )
        return MARHeadBundle(
            head_type="flowmatch",
            module=module,
            adapter=FlowMatchHeadAdapter(module),
        )

    if head_type == "meanflow":
        logit_cfg = _as_dict(cfg.get("logit_sampling", None))
        uncertainty_cfg = _as_dict(cfg.get("uncertainty_head", None))
        sampler_cfg = _as_dict(cfg.get("t_r_sampler", None))
        adaptive_cfg = _as_dict(cfg.get("adaptive_weight", None))
        guidance_cfg = _as_dict(cfg.get("guidance", None))
        module = MeanFlowLoss(
            target_channels=int(target_channels),
            z_channels=int(z_channels),
            depth=int(cfg.get("depth", legacy_diffloss_d)),
            width=int(cfg.get("width", legacy_diffloss_w)),
            num_sampling_steps=int(cfg.get("num_sampling_steps", legacy_num_sampling_steps)),
            grad_checkpointing=bool(cfg.get("grad_checkpointing", grad_checkpointing)),
            logit_sampling=bool(logit_cfg.get("enabled", False)),
            logit_mean=float(logit_cfg.get("mean", 0.0)),
            logit_std=float(logit_cfg.get("std", 1.0)),
            predict_uncertainty=bool(uncertainty_cfg.get("enabled", False)),
            uncertainty_logvar_min=float(uncertainty_cfg.get("logvar_min", -7.0)),
            uncertainty_logvar_max=float(uncertainty_cfg.get("logvar_max", 7.0)),
            output_space=str(cfg.get("output_space", "v")),
            t_r_distribution=str(sampler_cfg.get("distribution", "logit-normal")),
            ratio_r_not_equal_t=float(sampler_cfg.get("ratio_r_not_equal_t", 1.0)),
            condition_on=str(sampler_cfg.get("condition_on", "t_delta")),
            adaptive_loss_p=float(adaptive_cfg.get("p", 0.0)),
            adaptive_loss_c=float(adaptive_cfg.get("c", 1e-3)),
            guidance_enabled=bool(guidance_cfg.get("enabled", False)),
            guidance_omega=float(guidance_cfg.get("omega", 1.0)),
            guidance_kappa=float(guidance_cfg.get("kappa", 0.0)),
            guidance_uncond_prob=float(guidance_cfg.get("uncond_prob", 0.1)),
        )
        return MARHeadBundle(
            head_type="meanflow",
            module=module,
            adapter=FlowMatchHeadAdapter(module),
        )

    raise ValueError(
        "Unsupported MAR head type "
        f"'{head_type}'. Expected one of: diffloss, flowmatch, meanflow."
    )
