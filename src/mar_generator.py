from __future__ import annotations

from contextlib import nullcontext
import time
from typing import Any, Mapping, Optional

import torch
from torch import Tensor, nn
from torch.nn.modules.module import _IncompatibleKeys

from external.mar.models.mar import MAR
from src.mar_heads import build_mar_head, normalize_mar_head_cfg


class ExternalMARGenerator(nn.Module):
    """
    Adapter that exposes the generator interface expected by policy training/env
    while using the external MAR backbone + configurable head.
    """

    def __init__(
        self,
        N_patches: int,
        dim_patch: int,
        patch_size: int,
        n_classes: int,
        dim_latent: int,
        use_class_conditioning: bool,
        *,
        img_size: int = 16,
        vae_stride: int = 1,
        encoder_embed_dim: int = 768,
        encoder_depth: int = 12,
        encoder_num_heads: int = 12,
        decoder_embed_dim: int = 768,
        decoder_depth: int = 12,
        decoder_num_heads: int = 12,
        mlp_ratio: float = 4.0,
        vae_embed_dim: int = 16,
        mask_ratio_min: float = 0.7,
        label_drop_prob: float = 0.1,
        mar_num_classes: int = 1000,
        attn_dropout: float = 0.1,
        proj_dropout: float = 0.1,
        buffer_size: int = 64,
        diffloss_d: int = 3,
        diffloss_w: int = 1024,
        num_sampling_steps: int = 100,
        diffusion_batch_mul: int = 4,
        grad_checkpointing: bool = False,
        head: Optional[Mapping[str, Any]] = None,
    ) -> None:
        super().__init__()

        class_count = max(int(mar_num_classes), 1)
        self.mar = MAR(
            img_size=int(img_size),
            vae_stride=int(vae_stride),
            patch_size=int(patch_size),
            encoder_embed_dim=int(encoder_embed_dim),
            encoder_depth=int(encoder_depth),
            encoder_num_heads=int(encoder_num_heads),
            decoder_embed_dim=int(decoder_embed_dim),
            decoder_depth=int(decoder_depth),
            decoder_num_heads=int(decoder_num_heads),
            mlp_ratio=float(mlp_ratio),
            vae_embed_dim=int(vae_embed_dim),
            mask_ratio_min=float(mask_ratio_min),
            label_drop_prob=float(label_drop_prob),
            class_num=class_count,
            attn_dropout=float(attn_dropout),
            proj_dropout=float(proj_dropout),
            buffer_size=int(buffer_size),
            diffloss_d=int(diffloss_d),
            diffloss_w=int(diffloss_w),
            num_sampling_steps=str(int(num_sampling_steps)),
            diffusion_batch_mul=int(diffusion_batch_mul),
            grad_checkpointing=bool(grad_checkpointing),
        )

        self.N_patches = int(N_patches)
        self.patch_size = int(patch_size)
        self.dim_patch = int(dim_patch)
        # History latents are patch tokens for MAR; decoder condition vectors are internal.
        self.dim_latent = self.dim_patch
        self.diffusion_batch_mul = int(diffusion_batch_mul)
        self.use_class_conditioning = bool(use_class_conditioning)
        self.n_classes = int(n_classes)

        expected_seq_len = int(self.mar.seq_len)
        if self.N_patches != expected_seq_len:
            raise ValueError(
                f"N_patches mismatch: cfg={self.N_patches}, MAR expects {expected_seq_len}."
            )
        expected_dim_patch = int(self.mar.token_embed_dim)
        if self.dim_patch != expected_dim_patch:
            raise ValueError(
                f"dim_patch mismatch: cfg={self.dim_patch}, MAR expects {expected_dim_patch}."
            )

        decoder_norm_shape = getattr(self.mar.decoder_norm, "normalized_shape", (decoder_embed_dim,))
        if isinstance(decoder_norm_shape, (list, tuple)):
            z_channels = int(decoder_norm_shape[0])
        else:
            z_channels = int(decoder_norm_shape)

        head_bundle = build_mar_head(
            mar=self.mar,
            head_cfg=head,
            target_channels=self.dim_patch,
            z_channels=z_channels,
            legacy_diffloss_d=int(diffloss_d),
            legacy_diffloss_w=int(diffloss_w),
            legacy_num_sampling_steps=int(num_sampling_steps),
            grad_checkpointing=bool(grad_checkpointing),
        )
        self.head_type = head_bundle.head_type
        self.flow_head = head_bundle.module
        self._head_adapter = head_bundle.adapter
        head_cfg_normalized = normalize_mar_head_cfg(head)
        self._head_train_fp32 = bool(
            head_cfg_normalized.get("train_fp32", self.head_type in {"flowmatch", "meanflow"})
        )
        self._flow_init_from_mar_diffloss = bool(
            head_cfg_normalized.get("init_from_mar_diffloss", self.head_type == "flowmatch")
        )

        if hasattr(self.flow_head, "num_sampling_steps"):
            self.num_diffusion_steps = int(getattr(self.flow_head, "num_sampling_steps"))
        else:
            self.num_diffusion_steps = int(num_sampling_steps)

    def _raise_incompatible(self, missing: list[str], unexpected: list[str]) -> None:
        parts = ["Error(s) in loading state_dict for ExternalMARGenerator:"]
        if missing:
            parts.append("\tMissing key(s) in state_dict: " + ", ".join(sorted(missing)))
        if unexpected:
            parts.append("\tUnexpected key(s) in state_dict: " + ", ".join(sorted(unexpected)))
        raise RuntimeError("\n".join(parts))

    @staticmethod
    def _adapt_tensor_for_target(source: Tensor, target: Tensor) -> Optional[Tensor]:
        if source.shape == target.shape:
            return source
        # Support DiffLoss -> FlowMatch transfer for output projection where
        # DiffLoss can expose a larger output channel dimension.
        if (
            source.ndim == target.ndim
            and source.ndim >= 1
            and source.shape[1:] == target.shape[1:]
            and source.shape[0] >= target.shape[0]
        ):
            return source.narrow(0, 0, target.shape[0]).contiguous()
        return None

    def _build_flow_state_from_mar_diffloss(self) -> dict[str, Tensor]:
        diffloss = getattr(self.mar, "diffloss", None)
        if not isinstance(diffloss, nn.Module):
            return {}
        source_state = diffloss.state_dict()
        target_state = self.flow_head.state_dict()
        flow_state: dict[str, Tensor] = {}
        for key, target_value in target_state.items():
            source_value = source_state.get(key)
            if source_value is None:
                continue
            source_value = source_value.to(
                device=target_value.device,
                dtype=target_value.dtype,
            )
            adapted = self._adapt_tensor_for_target(source_value, target_value)
            if adapted is not None:
                flow_state[key] = adapted
        return flow_state

    @staticmethod
    def _is_legacy_diffloss_key(key: str) -> bool:
        return key.startswith("diffloss.") or key.startswith("mar.diffloss.")

    def _sanitize_mar_state_for_flowmatch(self, mar_state: Mapping[str, Any]) -> dict[str, Any]:
        """Drop diffloss keys that cannot map to the current MAR backbone."""
        if self.head_type != "flowmatch":
            return dict(mar_state)
        target_state = self.mar.state_dict()
        filtered_state: dict[str, Any] = {}
        for key, value in mar_state.items():
            if not key.startswith("diffloss."):
                filtered_state[key] = value
                continue
            target_value = target_state.get(key)
            if target_value is None:
                continue
            if (
                isinstance(value, Tensor)
                and isinstance(target_value, Tensor)
                and value.shape != target_value.shape
            ):
                continue
            filtered_state[key] = value
        return filtered_state

    def _drop_ignorable_flowmatch_mismatches(
        self,
        missing: list[str],
        unexpected: list[str],
    ) -> tuple[list[str], list[str]]:
        if self.head_type != "flowmatch":
            return missing, unexpected
        filtered_missing = [key for key in missing if not self._is_legacy_diffloss_key(key)]
        filtered_unexpected = [key for key in unexpected if not self._is_legacy_diffloss_key(key)]
        return filtered_missing, filtered_unexpected

    def load_state_dict(self, state_dict, strict: bool = True):
        if not isinstance(state_dict, dict):
            raise TypeError("state_dict must be a mapping.")

        keys = list(state_dict.keys())
        is_wrapper_format = any(k.startswith("mar.") or k.startswith("flow_head.") for k in keys)

        mar_state = {}
        flow_state = {}
        unexpected_top_level: list[str] = []
        if is_wrapper_format:
            for key, value in state_dict.items():
                if key.startswith("mar."):
                    mar_state[key[len("mar.") :]] = value
                elif key.startswith("flow_head."):
                    flow_state[key[len("flow_head.") :]] = value
                else:
                    unexpected_top_level.append(key)
        else:
            # Backward-compatible raw external MAR format (no wrapper prefixes).
            mar_state = dict(state_dict)
        mar_state = self._sanitize_mar_state_for_flowmatch(mar_state)

        mar_result = self.mar.load_state_dict(mar_state, strict=False)
        if is_wrapper_format:
            missing = [f"mar.{key}" for key in mar_result.missing_keys]
            unexpected = [f"mar.{key}" for key in mar_result.unexpected_keys]
        else:
            missing = list(mar_result.missing_keys)
            unexpected = list(mar_result.unexpected_keys)

        if self.head_type == "flowmatch":
            if not flow_state and self._flow_init_from_mar_diffloss:
                flow_state = self._build_flow_state_from_mar_diffloss()
            if flow_state:
                head_result = self.flow_head.load_state_dict(flow_state, strict=False)
                missing.extend([f"flow_head.{key}" for key in head_result.missing_keys])
                unexpected.extend([f"flow_head.{key}" for key in head_result.unexpected_keys])
        elif flow_state:
            unexpected.extend([f"flow_head.{key}" for key in flow_state.keys()])

        missing, unexpected = self._drop_ignorable_flowmatch_mismatches(missing, unexpected)
        unexpected.extend(unexpected_top_level)
        if strict and (missing or unexpected):
            self._raise_incompatible(missing, unexpected)
        return _IncompatibleKeys(missing, unexpected)

    def state_dict(self, *args, **kwargs):
        mar_state = self.mar.state_dict(*args, **kwargs)
        out = {f"mar.{key}": value for key, value in mar_state.items()}
        if self.head_type != "diffloss":
            flow_state = self.flow_head.state_dict(*args, **kwargs)
            out.update({f"flow_head.{key}": value for key, value in flow_state.items()})
        return out

    def init_kv_cache(self) -> None:
        return None

    def to_latent(self, patches: Tensor) -> Tensor:
        return patches

    def patchify(self, x: Tensor, patch_size: Optional[int] = None) -> Tensor:
        if patch_size is not None and int(patch_size) != self.patch_size:
            raise ValueError("patch_size argument mismatches generator patch_size.")
        return self.mar.patchify(x)

    def unpatchify(
        self,
        x: Tensor,
        patch_size: Optional[int] = None,
        h: Optional[int] = None,
        w: Optional[int] = None,
    ) -> Tensor:
        del h, w
        if patch_size is not None and int(patch_size) != self.patch_size:
            raise ValueError("patch_size argument mismatches generator patch_size.")
        return self.mar.unpatchify(x)

    def scatter_to_canonical(
        self,
        history: Tensor,
        history_idx: Tensor,
        mask: Optional[Tensor] = None,
    ) -> Tensor:
        batch_size = history.shape[0]
        canvas = history.new_zeros(batch_size, self.N_patches, self.dim_patch)
        if history.shape[1] == 0:
            return canvas
        if mask is None:
            valid = history_idx >= 0
        else:
            valid = mask.to(device=history.device, dtype=torch.bool) & (history_idx >= 0)
        safe_idx = history_idx.clamp(min=0, max=self.N_patches - 1)
        src = torch.where(valid.unsqueeze(-1), history, torch.zeros_like(history))
        canvas.scatter_(1, safe_idx.unsqueeze(-1).expand_as(src), src)
        return canvas

    def _class_embedding(
        self,
        condition: Optional[Tensor],
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        force_unconditional: bool = False,
    ) -> Tensor:
        if not self.use_class_conditioning:
            return self.mar.fake_latent.to(device=device, dtype=dtype).expand(batch_size, -1)

        if condition is None:
            if force_unconditional:
                return self.mar.fake_latent.to(device=device, dtype=dtype).expand(batch_size, -1)
            raise ValueError(
                "Class conditioning is enabled but no labels were provided. "
                "Ensure your dataset emits class labels (e.g. `cls.npy` for WebDataset latents)."
            )

        cond_raw = condition.to(device=device)
        if cond_raw.dim() > 1 and cond_raw.shape[-1] != 1:
            raise ValueError(
                "Condition labels must have shape (B,) or (B,1) for MAR class conditioning."
            )
        cond = cond_raw.to(dtype=torch.long).view(-1)
        if cond.shape[0] != batch_size:
            raise ValueError("Condition batch size mismatch.")
        if torch.any(cond < 0):
            raise ValueError(
                "Class conditioning labels contain negative values. "
                "This usually means label extraction failed (e.g. missing `cls.npy`)."
            )
        if self.mar.num_classes > 0 and torch.any(cond >= self.mar.num_classes):
            raise ValueError(
                f"Class conditioning labels exceed configured class range [0, {self.mar.num_classes - 1}]."
            )
        return self.mar.class_emb(cond).to(dtype=dtype)

    def _decode_queries(
        self,
        history: Tensor,
        history_idx: Tensor,
        query_idx: Tensor,
        condition: Optional[Tensor],
        *,
        history_mask: Optional[Tensor] = None,
        force_unconditional: bool = False,
    ) -> Tensor:
        if query_idx.dim() == 1:
            query_idx = query_idx.unsqueeze(1)

        batch_size = history.shape[0]
        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(device=history.device, dtype=torch.bool)

        tokens = history.new_zeros(batch_size, self.N_patches, self.dim_patch)
        masked = torch.ones(batch_size, self.N_patches, device=history.device, dtype=history.dtype)
        if history.shape[1] > 0:
            valid = history_mask & (history_idx >= 0)
            safe_idx = history_idx.clamp(min=0, max=self.N_patches - 1)
            src = torch.where(valid.unsqueeze(-1), history, torch.zeros_like(history))
            tokens.scatter_(1, safe_idx.unsqueeze(-1).expand_as(src), src)
            observed = valid.to(dtype=masked.dtype)
            masked.scatter_(1, safe_idx, 1.0 - observed)

        class_embedding = self._class_embedding(
            condition,
            batch_size,
            device=history.device,
            dtype=tokens.dtype,
            force_unconditional=force_unconditional,
        )
        encoded = self.mar.forward_mae_encoder(tokens, masked, class_embedding)
        z_all = self.mar.forward_mae_decoder(encoded, masked)

        query_valid = query_idx >= 0
        safe_query_idx = query_idx.clamp(min=0, max=self.N_patches - 1)
        z_query = torch.gather(
            z_all,
            1,
            safe_query_idx.unsqueeze(-1).expand(-1, -1, z_all.shape[-1]),
        )
        z_query = torch.where(query_valid.unsqueeze(-1), z_query, torch.zeros_like(z_query))
        return z_query

    def forward(
        self,
        history: Tensor,
        history_idx: Tensor,
        query_idx: Tensor,
        condition: Optional[Tensor],
        *,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        force_unconditional: bool = False,
        causal: bool = False,
        cache: Optional[Any] = None,
        return_attn: bool = False,
        return_train_loss: bool = False,
        return_mar_forward_loss: bool = False,
        patch_tokens: Optional[Tensor] = None,
        target: Optional[Tensor] = None,
        deterministic_loss: bool = False,
        return_per_sample: bool = False,
        return_per_step: bool = False,
        loss_mask: Optional[Tensor] = None,
    ):
        del history_is_latent, causal, cache
        if return_mar_forward_loss:
            if patch_tokens is None:
                raise ValueError(
                    "patch_tokens must be provided when return_mar_forward_loss=True."
                )
            return self.mar_forward_loss(
                patch_tokens=patch_tokens,
                condition=condition,
                deterministic_loss=deterministic_loss,
            )
        if return_train_loss:
            if target is None:
                raise ValueError("target must be provided when return_train_loss=True.")
            return self.train_step(
                history=history,
                history_idx=history_idx,
                query_idx=query_idx,
                condition=condition,
                target=target,
                deterministic_loss=deterministic_loss,
                history_mask=history_mask,
                return_per_sample=return_per_sample,
                return_per_step=return_per_step,
                loss_mask=loss_mask,
            )

        z_query = self._decode_queries(
            history=history,
            history_idx=history_idx,
            query_idx=query_idx,
            condition=condition,
            history_mask=history_mask,
            force_unconditional=force_unconditional,
        )
        if return_attn:
            return z_query, None
        return z_query

    def train_step(
        self,
        history: Tensor,
        history_idx: Tensor,
        query_idx: Tensor,
        condition: Optional[Tensor],
        target: Tensor,
        deterministic_loss: bool = False,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        return_per_sample: bool = False,
        return_per_step: bool = False,
        loss_mask: Optional[Tensor] = None,
    ):
        del history_is_latent
        use_guidance_pair = bool(
            self.head_type == "meanflow"
            and getattr(self.flow_head, "guidance_enabled", False)
            and self.use_class_conditioning
            and condition is not None
        )
        if use_guidance_pair:
            z_query_cond = self._decode_queries(
                history=history,
                history_idx=history_idx,
                query_idx=query_idx,
                condition=condition,
                history_mask=history_mask,
                force_unconditional=False,
            )
            z_query_uncond = self._decode_queries(
                history=history,
                history_idx=history_idx,
                query_idx=query_idx,
                condition=None,
                history_mask=history_mask,
                force_unconditional=True,
            )
            target_flat = target.reshape(-1, self.dim_patch)
            z_flat = torch.cat(
                [
                    z_query_cond.reshape(-1, z_query_cond.shape[-1]),
                    z_query_uncond.reshape(-1, z_query_uncond.shape[-1]),
                ],
                dim=0,
            )
            target_flat = torch.cat([target_flat, target_flat], dim=0)
        else:
            z_query = self._decode_queries(
                history=history,
                history_idx=history_idx,
                query_idx=query_idx,
                condition=condition,
                history_mask=history_mask,
            )
            target_flat = target.reshape(-1, self.dim_patch)
            z_flat = z_query.reshape(-1, z_query.shape[-1])

        reduction = "none" if (return_per_sample or return_per_step or loss_mask is not None) else "mean"
        batch_mul = int(self.diffusion_batch_mul)
        target_loss = target_flat
        z_loss = z_flat
        loss_context = nullcontext()
        if self._head_train_fp32:
            target_loss = target_loss.float()
            z_loss = z_loss.float()
            if z_loss.device.type == "cuda":
                loss_context = torch.autocast(device_type="cuda", enabled=False)

        if batch_mul <= 1:
            head_kwargs = {"guidance_pair": True} if use_guidance_pair else {}
            with loss_context:
                loss = self._head_adapter.loss(
                    target=target_loss,
                    z=z_loss,
                    deterministic=deterministic_loss,
                    loss_weight=None,
                    reduction=reduction,
                    **head_kwargs,
                )
        else:
            target_rep = target_loss.repeat(batch_mul, 1)
            z_rep = z_loss.repeat(batch_mul, 1)
            head_kwargs = {"guidance_pair": True} if use_guidance_pair else {}
            with loss_context:
                loss = self._head_adapter.loss(
                    target=target_rep,
                    z=z_rep,
                    deterministic=deterministic_loss,
                    loss_weight=None,
                    reduction=reduction,
                    **head_kwargs,
                )
            if reduction == "none":
                loss = loss.view(batch_mul, -1).mean(dim=0)

        if not (return_per_sample or return_per_step or loss_mask is not None):
            return loss

        batch_size = history.shape[0]
        query_len = query_idx.shape[1] if query_idx.dim() > 1 else 1
        loss = loss.view(batch_size, query_len)

        mask = None
        if loss_mask is not None:
            mask = loss_mask.to(device=loss.device)
            if mask.dtype != loss.dtype:
                mask = mask.to(dtype=loss.dtype)
            loss = loss * mask

        if return_per_step:
            return loss
        if mask is None:
            return loss.mean(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return loss.sum(dim=1) / denom

    def mar_forward_loss(
        self,
        *,
        patch_tokens: Tensor,
        condition: Optional[Tensor],
        deterministic_loss: bool = False,
    ) -> Tensor:
        """Native MAR pretraining objective: random masking over canonical tokens."""
        if patch_tokens.dim() != 3:
            raise ValueError("patch_tokens must have shape (B, N, dim_patch).")
        if patch_tokens.shape[1] != self.N_patches or patch_tokens.shape[2] != self.dim_patch:
            raise ValueError(
                f"patch_tokens shape mismatch, expected (B, {self.N_patches}, {self.dim_patch}), "
                f"got {tuple(patch_tokens.shape)}."
            )

        bsz = int(patch_tokens.shape[0])
        orders = self.mar.sample_orders(bsz=bsz)
        mask = self.mar.random_masking(patch_tokens, orders)
        class_embedding = self._class_embedding(
            condition,
            bsz,
            device=patch_tokens.device,
            dtype=patch_tokens.dtype,
        )
        encoded = self.mar.forward_mae_encoder(patch_tokens, mask, class_embedding)
        z_cond = self.mar.forward_mae_decoder(encoded, mask)

        use_guidance_pair = bool(
            self.head_type == "meanflow"
            and getattr(self.flow_head, "guidance_enabled", False)
            and self.use_class_conditioning
            and condition is not None
        )
        if use_guidance_pair:
            class_embedding_uncond = self._class_embedding(
                None,
                bsz,
                device=patch_tokens.device,
                dtype=patch_tokens.dtype,
                force_unconditional=True,
            )
            encoded_uncond = self.mar.forward_mae_encoder(
                patch_tokens, mask, class_embedding_uncond
            )
            z_uncond = self.mar.forward_mae_decoder(encoded_uncond, mask)

        target_flat = patch_tokens.detach().reshape(-1, self.dim_patch)
        z_flat = z_cond.reshape(-1, z_cond.shape[-1])
        mask_flat = mask.reshape(-1).to(dtype=target_flat.dtype, device=target_flat.device)
        if use_guidance_pair:
            z_uncond_flat = z_uncond.reshape(-1, z_uncond.shape[-1])
            z_flat = torch.cat([z_flat, z_uncond_flat], dim=0)
            target_flat = torch.cat([target_flat, target_flat], dim=0)
            mask_flat = torch.cat([mask_flat, mask_flat], dim=0)

        batch_mul = int(self.diffusion_batch_mul)
        target_loss = target_flat
        z_loss = z_flat
        weight_loss = mask_flat
        loss_context = nullcontext()
        if self._head_train_fp32:
            target_loss = target_loss.float()
            z_loss = z_loss.float()
            weight_loss = weight_loss.float()
            if z_loss.device.type == "cuda":
                loss_context = torch.autocast(device_type="cuda", enabled=False)

        if batch_mul > 1:
            target_loss = target_loss.repeat(batch_mul, 1)
            z_loss = z_loss.repeat(batch_mul, 1)
            weight_loss = weight_loss.repeat(batch_mul)

        head_kwargs = {"guidance_pair": True} if use_guidance_pair else {}
        with loss_context:
            loss = self._head_adapter.loss(
                target=target_loss,
                z=z_loss,
                deterministic=deterministic_loss,
                loss_weight=weight_loss,
                reduction="mean",
                **head_kwargs,
            )
        return loss

    def generate(
        self,
        history: Tensor,
        history_idx: Tensor,
        query_idx: Tensor,
        condition: Optional[Tensor],
        cfg_scale: float = 1.0,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        cache: Optional[Any] = None,
        return_attn: bool = False,
        return_log_prob: bool = False,
        log_prob_target: Optional[Tensor] = None,
        log_prob_use_jacfwd: bool = True,
        log_prob_noise: Optional[Tensor] = None,
        divergence_method: str = "exact",
        hutchinson_noise_type: str = "rademacher",
        hutchinson_samples: int = 1,
        log_prob_compile: bool = False,
        return_timing: bool = False,
    ):
        if cfg_scale <= 0.0:
            raise ValueError("cfg_scale must be > 0.")
        if cfg_scale != 1.0 and return_log_prob:
            raise ValueError("return_log_prob is only supported with cfg_scale=1.0.")
        if cfg_scale != 1.0 and not self.use_class_conditioning:
            raise ValueError("cfg_scale != 1.0 requires class conditioning to be enabled.")
        if cfg_scale != 1.0 and condition is None:
            raise ValueError("cfg_scale != 1.0 requires class labels for conditional sampling.")

        if return_timing and return_attn:
            raise ValueError("return_timing is not supported together with return_attn.")

        timing: dict[str, float] | None = {} if return_timing else None

        def _time_call(key: str, fn):
            if timing is None:
                return fn()
            device = history.device
            if device.type == "cuda":
                torch.cuda.synchronize(device=device)
            start = time.perf_counter()
            out = fn()
            if device.type == "cuda":
                torch.cuda.synchronize(device=device)
            timing[key] = timing.get(key, 0.0) + (time.perf_counter() - start)
            return out

        del history_is_latent, cache
        if cfg_scale != 1.0:
            cond_out = _time_call(
                "conditioning_forward",
                lambda: self._decode_queries(
                    history=history,
                    history_idx=history_idx,
                    query_idx=query_idx,
                    condition=condition,
                    history_mask=history_mask,
                    force_unconditional=False,
                ),
            )
            if return_attn:
                # Attention maps for CFG mode are not currently exposed from MAR.
                # Keep parity with existing API by returning None for attention.
                pass
            uncond_out = self._decode_queries(
                history=history,
                history_idx=history_idx,
                query_idx=query_idx,
                condition=None,
                history_mask=history_mask,
                force_unconditional=True,
            )
            cond_flat = cond_out.reshape(-1, cond_out.shape[-1])
            uncond_flat = uncond_out.reshape(-1, uncond_out.shape[-1])
            flat_z = torch.cat([cond_flat, uncond_flat], dim=0)
        else:
            decoder_out = _time_call(
                "conditioning_forward",
                lambda: self._decode_queries(
                    history=history,
                    history_idx=history_idx,
                    query_idx=query_idx,
                    condition=condition,
                    history_mask=history_mask,
                    force_unconditional=False,
                ),
            )
            flat_z = decoder_out.reshape(-1, decoder_out.shape[-1])
        query_len = query_idx.shape[1] if query_idx.dim() > 1 else 1

        if return_log_prob:
            sample_with_log_prob_fn = (
                self._head_adapter.sample_with_log_prob_compiled
                if log_prob_compile
                else self._head_adapter.sample_with_log_prob
            )
            log_prob_fn = (
                self._head_adapter.log_prob_compiled
                if log_prob_compile
                else self._head_adapter.log_prob
            )
            if log_prob_target is None:
                noise_flat = None
                if log_prob_noise is not None:
                    if log_prob_noise.dim() == 3:
                        noise_flat = log_prob_noise.reshape(-1, self.dim_patch)
                    elif log_prob_noise.dim() == 2:
                        noise_flat = log_prob_noise
                    else:
                        raise ValueError("log_prob_noise must have shape (B, N, dim_patch) or (B*N, dim_patch).")
                sampled_flat, log_prob_flat = _time_call(
                    "logprob_sample_with_log_prob",
                    lambda: sample_with_log_prob_fn(
                        z=flat_z,
                        cfg=cfg_scale,
                        use_jacfwd=log_prob_use_jacfwd,
                        divergence_method=divergence_method,
                        hutchinson_noise_type=hutchinson_noise_type,
                        hutchinson_samples=hutchinson_samples,
                        noise=noise_flat,
                    ),
                )
            else:
                target_flat = (
                    log_prob_target.reshape(-1, self.dim_patch)
                    if log_prob_target.dim() == 3
                    else log_prob_target
                )
                sampled_flat = _time_call(
                    "diffusion_sample",
                    lambda: self._head_adapter.sample(z=flat_z, cfg=cfg_scale, temperature=1.0),
                )
                log_prob_flat = _time_call(
                    "logprob_log_prob_eval",
                    lambda: log_prob_fn(
                        x=target_flat,
                        z=flat_z,
                        use_jacfwd=log_prob_use_jacfwd,
                        divergence_method=divergence_method,
                        hutchinson_noise_type=hutchinson_noise_type,
                        hutchinson_samples=hutchinson_samples,
                    ),
                )
            sampled_patch = sampled_flat.view(-1, query_len, self.dim_patch)
            sampled_patch_latent = self.to_latent(sampled_patch)
            log_prob = log_prob_flat.view(-1, query_len)
            if return_attn:
                return sampled_patch, sampled_patch_latent, log_prob, None
            if timing is not None:
                return sampled_patch, sampled_patch_latent, log_prob, timing
            return sampled_patch, sampled_patch_latent, log_prob

        sampled_flat = _time_call(
            "diffusion_sample",
            lambda: self._head_adapter.sample(z=flat_z, cfg=cfg_scale, temperature=1.0),
        )
        if cfg_scale != 1.0:
            sampled_flat = sampled_flat[: sampled_flat.shape[0] // 2]
        sampled_patch = sampled_flat.view(-1, query_len, self.dim_patch)
        sampled_patch_latent = self.to_latent(sampled_patch)
        if return_attn:
            return sampled_patch, sampled_patch_latent, None
        if timing is not None:
            return sampled_patch, sampled_patch_latent, timing
        return sampled_patch, sampled_patch_latent
