from __future__ import annotations

import time
from typing import Any, Optional

import torch
from torch import Tensor, nn

from external.mar.models.mar import MAR


class ExternalMARGenerator(nn.Module):
    """
    Adapter that exposes the generator interface expected by policy training/env
    while using the external MAR backbone + diffusion head.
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
        self.num_diffusion_steps = int(num_sampling_steps)
        self.diffusion_batch_mul = int(diffusion_batch_mul)
        self.use_class_conditioning = bool(use_class_conditioning)
        self.n_classes = int(n_classes)
        self.flow_head = self.mar.diffloss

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

    def load_state_dict(self, state_dict, strict: bool = True):
        # External MAR checkpoints store raw MAR keys (no wrapper prefix).
        return self.mar.load_state_dict(state_dict, strict=strict)

    def state_dict(self, *args, **kwargs):
        return self.mar.state_dict(*args, **kwargs)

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
    ) -> Tensor:
        if self.use_class_conditioning and condition is not None:
            cond = condition.to(device=device, dtype=torch.long).view(-1)
            if cond.shape[0] != batch_size:
                raise ValueError("Condition batch size mismatch.")
            if self.mar.num_classes > 0:
                cond = cond.clamp(min=0, max=self.mar.num_classes - 1)
            return self.mar.class_emb(cond).to(dtype=dtype)
        return self.mar.fake_latent.to(device=device, dtype=dtype).expand(batch_size, -1)

    def _decode_queries(
        self,
        history: Tensor,
        history_idx: Tensor,
        query_idx: Tensor,
        condition: Optional[Tensor],
        *,
        history_mask: Optional[Tensor] = None,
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
        causal: bool = False,
        cache: Optional[Any] = None,
        return_attn: bool = False,
        return_train_loss: bool = False,
        target: Optional[Tensor] = None,
        deterministic_loss: bool = False,
        return_per_sample: bool = False,
        return_per_step: bool = False,
        loss_mask: Optional[Tensor] = None,
    ):
        del history_is_latent, causal, cache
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
        del deterministic_loss, history_is_latent, return_per_sample, return_per_step, loss_mask
        z_query = self._decode_queries(
            history=history,
            history_idx=history_idx,
            query_idx=query_idx,
            condition=condition,
            history_mask=history_mask,
        )
        target_flat = target.reshape(-1, self.dim_patch)
        z_flat = z_query.reshape(-1, z_query.shape[-1])
        return self.flow_head(target=target_flat, z=z_flat, mask=None)

    def generate(
        self,
        history: Tensor,
        history_idx: Tensor,
        query_idx: Tensor,
        condition: Optional[Tensor],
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

        del history_is_latent, cache, log_prob_compile
        decoder_out = _time_call(
            "conditioning_forward",
            lambda: self._decode_queries(
                history=history,
                history_idx=history_idx,
                query_idx=query_idx,
                condition=condition,
                history_mask=history_mask,
            ),
        )
        flat_z = decoder_out.reshape(-1, decoder_out.shape[-1])
        query_len = query_idx.shape[1] if query_idx.dim() > 1 else 1

        if return_log_prob:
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
                    lambda: self.flow_head.sample_with_log_prob(
                        z=flat_z,
                        cfg=1.0,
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
                    lambda: self.flow_head.sample(z=flat_z, cfg=1.0),
                )
                log_prob_flat = _time_call(
                    "logprob_log_prob_eval",
                    lambda: self.flow_head.log_prob(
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
            lambda: self.flow_head.sample(z=flat_z, cfg=1.0),
        )
        sampled_patch = sampled_flat.view(-1, query_len, self.dim_patch)
        sampled_patch_latent = self.to_latent(sampled_patch)
        if return_attn:
            return sampled_patch, sampled_patch_latent, None
        if timing is not None:
            return sampled_patch, sampled_patch_latent, timing
        return sampled_patch, sampled_patch_latent
