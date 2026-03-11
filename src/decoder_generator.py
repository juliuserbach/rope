from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn

from x_transformers.attend import Intermediates
from x_transformers.x_transformers import (
    Attention,
    FeedForward,
    Encoder,
    RotaryEmbedding,
    ViTransformerWrapper,
)
from src import diffusion_loss
from src.vae import AutoencoderKL


@dataclass
class DecoderKVCache:
    """
    Lightweight container tracking cached key/value projections per decoder layer.
    """
    layer_states: list[Intermediates | None]
    cached_len: int = 0
    last_hidden: Tensor | None = None
    key_padding_mask: Tensor | None = None

    def clone(self) -> "DecoderKVCache":
        return DecoderKVCache(
            layer_states=list(self.layer_states),
            cached_len=self.cached_len,
            last_hidden=self.last_hidden,
            key_padding_mask=self.key_padding_mask,
        )


@dataclass
class GeneratorKVCache:
    """
    KV caches for generators that optionally use a history encoder.
    """
    history: DecoderKVCache | None = None
    decoder: DecoderKVCache | None = None
    random_start_token: Tensor | None = None

    def clone(self) -> "GeneratorKVCache":
        return GeneratorKVCache(
            history=self.history.clone() if self.history is not None else None,
            decoder=self.decoder.clone() if self.decoder is not None else None,
            random_start_token=(
                self.random_start_token.clone() if self.random_start_token is not None else None
            ),
        )

class ArbitraryOrderDecoder(nn.Module):
    """
    A causal decode which can generate image patches in arbitrary order.
    """
    def __init__(
        self,
        dim_latent: int,
        depth: int,
        heads: int,
        ff_mult: int = 4,
        dropout: float = 0.0,
        flash: bool = False,
        causal: bool = True,
    ):
        super().__init__()
        
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(_DecoderBlock(
                dim=dim_latent,
                heads=heads,
                mlp_ratio=ff_mult,
                dropout=dropout,
                flash=flash,
                causal=causal,
            ))

    def init_cache(self) -> DecoderKVCache:
        """Create an empty cache matching the decoder depth."""
        return DecoderKVCache(layer_states=[None] * len(self.layers))

    def forward(
        self,
        x: Tensor,
        context: Tensor,
        *,
        attn_mask: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None,
        rotary_pos_emb=None,
        context_rotary_pos_emb=None,
        return_attn: bool = False,
        cache: DecoderKVCache | None = None,
    ) -> Tuple[Tensor, Optional[List[Intermediates]]]:
        """
        Args:
            x:       (B, seq_len, dim_latent) query embeddings for each patch.
            context: (B, context_len, dim_latent) encoder output to condition on.
            return_attn: Whether to return attention intermediates for analysis.
        Returns:
            decoder_out: (B, seq_len, dim_latent) conditioning vectors per patch. Known
                         locations are zeroed so callers can safely index by action.
            If `return_attn` is True, also returns a list with the attention intermediates
            (one per decoder layer).
        """
        use_cache = cache is not None
        if use_cache and len(cache.layer_states) != len(self.layers):
            raise ValueError("DecoderKVCache has mismatched number of layers.")

        attn_intermediates: List[Intermediates] | None = [] if return_attn else None

        cached_len = cache.cached_len if use_cache else 0
        if cached_len > context.size(1):
            raise ValueError("Cached context length exceeds provided context.")

        new_context = context[:, cached_len:, :]
        new_context_mask = None
        if context_mask is not None:
            # When KV cache is active, attention keys are [cached, new], so the mask
            # must describe the full key sequence length (not just the uncached tail).
            if use_cache and cached_len > 0:
                new_context_mask = context_mask
            else:
                # keep context padding mask aligned with the uncached slice
                new_context_mask = context_mask[..., cached_len:]

        for idx, layer in enumerate(self.layers):
            layer_cache = cache.layer_states[idx] if use_cache else None
            x, layer_intermediates, cache_update = layer(
                x,
                new_context,
                attn_mask=attn_mask,
                mask=mask,
                context_mask=new_context_mask,
                rotary_pos_emb=rotary_pos_emb,
                context_rotary_pos_emb=context_rotary_pos_emb,
                record_attn=return_attn,
                cache=layer_cache,
                need_cache=use_cache,
            )
            if return_attn:
                attn_intermediates.append(layer_intermediates)
            if use_cache:
                cache.layer_states[idx] = cache_update if cache_update is not None else layer_cache

        if use_cache:
            cache.cached_len = context.size(1)

        return (x, attn_intermediates) if return_attn else (x, None)



class _DecoderBlock(nn.Module):
    """
    Decoder block with cross-attention and feed-forward layers.
    The decoder takes in query embeddings and context vectors from an encoder.
    """
    def __init__(
        self,
        *,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        flash: bool = False,
        causal: bool = True,
    ) -> None:
        super().__init__()
        self.attn = Attention(
            dim=dim,
            dim_head=dim // heads,
            heads=heads,
            causal=causal,
            dropout=dropout,
            flash=flash,
            # cross_attention=True
        )
        self.ff = FeedForward(
            dim=dim,
            mult=mlp_ratio,
            dropout=dropout,
        )   
        self.attn_dropout = nn.Dropout(dropout)
        self.norm_attn = nn.LayerNorm(dim)
        self.norm_ff = nn.LayerNorm(dim)
    
    def forward(
        self,
        queries: Tensor,
        context: Tensor,
        *,
        attn_mask: Optional[Tensor],
        mask: Optional[Tensor],
        context_mask: Optional[Tensor],
        record_attn: bool = False,
        cache: Intermediates | None = None,
        need_cache: bool = False,
        rotary_pos_emb=None,
        context_rotary_pos_emb=None,
    ) -> Tuple[Tensor, Optional[Intermediates], Intermediates | None]:
        # Cross-attention
        attn_inputs = dict(
            context=context,
            mask=mask,
            context_mask=context_mask,
            attn_mask=attn_mask,
        )
        if cache is not None:
            attn_inputs["cache"] = cache
        return_intermediates = record_attn or need_cache
        attn_inputs["return_intermediates"] = return_intermediates
        attend_module = getattr(self.attn, "attend", None)
        original_flash = getattr(attend_module, "flash", False) if attend_module is not None else False
        disable_flash = record_attn and original_flash
        if disable_flash and attend_module is not None:
            attend_module.flash = False
        try:
            attn_result = self.attn(
                self.norm_attn(queries),
                rotary_pos_emb=rotary_pos_emb,
                context_rotary_pos_emb=context_rotary_pos_emb,
                **attn_inputs,
            )
        finally:
            if disable_flash and attend_module is not None:
                attend_module.flash = original_flash
        if return_intermediates:
            attn_out, intermediates = attn_result
        else:
            attn_out, intermediates = attn_result, None
        queries = queries + self.attn_dropout(attn_out)

        # Feed-forward
        ff_out = self.ff(self.norm_ff(queries))
        queries = queries + ff_out

        attn_info = intermediates if record_attn else None
        cache_out = intermediates if need_cache else None
        return queries, attn_info, cache_out

        
class _SelfAttnBlock(nn.Module):
    """
    Self-attention block used by the causal-sequence generator.
    """
    def __init__(
        self,
        *,
        dim: int,
        heads: int,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        flash: bool = False,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.attn = Attention(
            dim=dim,
            dim_head=dim // heads,
            heads=heads,
            causal=causal,
            dropout=dropout,
            flash=flash,
        )
        self.ff = FeedForward(
            dim=dim,
            mult=mlp_ratio,
            dropout=dropout,
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.norm_attn = nn.LayerNorm(dim)
        self.norm_ff = nn.LayerNorm(dim)

    def forward(
        self,
        x: Tensor,
        *,
        attn_mask: Optional[Tensor],
        mask: Optional[Tensor],
        record_attn: bool = False,
        cache: Intermediates | None = None,
        need_cache: bool = False,
        rotary_pos_emb=None,
    ) -> Tuple[Tensor, Optional[Intermediates], Intermediates | None]:
        attn_inputs = dict(
            mask=mask,
            attn_mask=attn_mask,
        )
        if cache is not None:
            attn_inputs["cache"] = cache
        return_intermediates = record_attn or need_cache
        attn_inputs["return_intermediates"] = return_intermediates
        attend_module = getattr(self.attn, "attend", None)
        original_flash = getattr(attend_module, "flash", False) if attend_module is not None else False
        disable_flash = record_attn and original_flash
        if disable_flash and attend_module is not None:
            attend_module.flash = False
        try:
            attn_result = self.attn(
                self.norm_attn(x),
                rotary_pos_emb=rotary_pos_emb,
                **attn_inputs,
            )
        finally:
            if disable_flash and attend_module is not None:
                attend_module.flash = original_flash
        if return_intermediates:
            attn_out, intermediates = attn_result
        else:
            attn_out, intermediates = attn_result, None
        x = x + self.attn_dropout(attn_out)
        ff_out = self.ff(self.norm_ff(x))
        x = x + ff_out

        attn_info = intermediates if record_attn else None
        cache_out = intermediates if need_cache else None
        return x, attn_info, cache_out


class CausalSequenceDecoder(nn.Module):
    """
    Self-attention decoder for causal-sequence generation.
    """
    def __init__(
        self,
        dim_latent: int,
        depth: int,
        heads: int,
        ff_mult: int = 4,
        dropout: float = 0.0,
        flash: bool = False,
        causal: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(depth):
            self.layers.append(_SelfAttnBlock(
                dim=dim_latent,
                heads=heads,
                mlp_ratio=ff_mult,
                dropout=dropout,
                flash=flash,
                causal=causal,
            ))

    def init_cache(self) -> DecoderKVCache:
        """Create an empty cache matching the decoder depth."""
        return DecoderKVCache(layer_states=[None] * len(self.layers))

    def forward(
        self,
        x: Tensor,
        *,
        attn_mask: Optional[Tensor] = None,
        mask: Optional[Tensor] = None,
        rotary_pos_emb=None,
        return_attn: bool = False,
        cache: DecoderKVCache | None = None,
    ) -> Tuple[Tensor, Optional[List[Intermediates]]]:
        use_cache = cache is not None
        if use_cache and len(cache.layer_states) != len(self.layers):
            raise ValueError("DecoderKVCache has mismatched number of layers.")

        if return_attn and use_cache:
            # Attention intermediates are easiest to reason about without cache reuse.
            use_cache = False
            cache = None

        attn_intermediates: List[Intermediates] | None = [] if return_attn else None

        total_len = x.size(1)
        cached_len = cache.cached_len if use_cache else 0
        if cached_len > total_len:
            raise ValueError("Cached length exceeds provided sequence length.")

        if use_cache and cached_len > 0:
            if cache.last_hidden is None:
                cached_len = 0
            elif cached_len == total_len:
                return cache.last_hidden, None

        if use_cache and cached_len > 0:
            new_x = x[:, cached_len:, :]
            # With cached keys/values, keep full mask over the complete key length.
            new_mask = mask
            new_attn_mask = None
            if attn_mask is not None:
                new_attn_mask = attn_mask[..., cached_len:, :total_len]
            for idx, layer in enumerate(self.layers):
                layer_cache = cache.layer_states[idx]
                new_x, layer_intermediates, cache_update = layer(
                    new_x,
                    attn_mask=new_attn_mask,
                    mask=new_mask,
                    rotary_pos_emb=rotary_pos_emb,
                    record_attn=return_attn,
                    cache=layer_cache,
                    need_cache=True,
                )
                if return_attn:
                    attn_intermediates.append(layer_intermediates)
                cache.layer_states[idx] = cache_update if cache_update is not None else layer_cache
            x = torch.cat([cache.last_hidden, new_x], dim=1)
        else:
            for idx, layer in enumerate(self.layers):
                layer_cache = cache.layer_states[idx] if use_cache else None
                x, layer_intermediates, cache_update = layer(
                    x,
                    attn_mask=attn_mask,
                    mask=mask,
                    rotary_pos_emb=rotary_pos_emb,
                    record_attn=return_attn,
                    cache=layer_cache,
                    need_cache=use_cache,
                )
                if return_attn:
                    attn_intermediates.append(layer_intermediates)
                if use_cache:
                    cache.layer_states[idx] = cache_update if cache_update is not None else layer_cache

        if use_cache:
            cache.cached_len = total_len
            cache.last_hidden = x
            cache.key_padding_mask = mask

        return (x, attn_intermediates) if return_attn else (x, None)

class ArbitraryOrderGenerator(nn.Module):
    SUPPORTED_POSITIONAL_EMBEDDINGS = {"learned", "sinusoidal", "rope"}

    def __init__(
        self,
        decoder: ArbitraryOrderDecoder,
        N_patches,
        patch_size,
        n_classes,
        dim_latent,
        dim_patch,
        positional_embedding: str = "learned",
        num_diffusion_steps: int = 10,
        diffusion_depth: int = 4,
        diffusion_width: int = 128,
        diffusion_batch_mul: int = 4,
        logit_sampling: Optional[dict] = None,
        logit_sampling_enabled: bool = False,
        logit_sampling_mean: float = 0.0,
        logit_sampling_std: float = 1.0,
        uncertainty_head: Optional[dict] = None,
        predict_uncertainty: bool = False,
        uncertainty_logvar_min: float = -7.0,
        uncertainty_logvar_max: float = 7.0,
        output_space: str = "v",
        use_class_conditioning: bool = True,
        use_random_start_token: bool = False,
        label_drop_prob: float = 0.0,
        n_memory_buffer_tokens: int = 0,
        n_buffer_tokens: int = 0,
        history_encoder: CausalSequenceDecoder | None = None,
    ):
        super().__init__()
        self.decoder = decoder
        self.history_encoder = history_encoder
        self.dim_latent = dim_latent
        self.dim_patch = dim_patch
        self.patch_size = patch_size
        self.diffusion_batch_mul = diffusion_batch_mul
        self.n_classes = int(n_classes)
        self.N_patches = N_patches
        self.use_class_conditioning = bool(use_class_conditioning)
        self.use_random_start_token = bool(use_random_start_token)
        self.label_drop_prob = float(label_drop_prob)
        if not 0.0 <= self.label_drop_prob <= 1.0:
            raise ValueError("label_drop_prob must be in [0, 1].")

        pos_embed_type = positional_embedding.lower()
        if pos_embed_type not in self.SUPPORTED_POSITIONAL_EMBEDDINGS:
            raise ValueError(
                f"Unsupported positional embedding '{positional_embedding}'. "
                f"Choose from {sorted(self.SUPPORTED_POSITIONAL_EMBEDDINGS)}."
            )
        self.positional_embedding = pos_embed_type

        self.position_embeddings = None
        self.register_buffer("sinusoidal_positions", None, persistent=False)
        self.rotary_pos_emb = None
        self.history_rotary_pos_emb = None
        self.register_parameter("query_token", None)

        if self.positional_embedding == "learned":
            self.position_embeddings = nn.Embedding(N_patches, dim_latent)
        elif self.positional_embedding == "rope":
            dim_head = decoder.layers[0].attn.dim_head
            if dim_head % 2 != 0:
                raise ValueError(
                    f"RoPE requires an even attention head dimension, got dim_head={dim_head}."
                )
            self.rotary_pos_emb = RotaryEmbedding(dim_head)
            self.query_token = nn.Parameter(
                torch.randn(1, 1, dim_latent) * (dim_latent ** -0.5)
            )
            if self.history_encoder is not None:
                history_dim_head = self.history_encoder.layers[0].attn.dim_head
                if history_dim_head % 2 != 0:
                    raise ValueError(
                        "RoPE for history encoder requires an even attention head dimension, "
                        f"got dim_head={history_dim_head}."
                    )
                if history_dim_head == dim_head:
                    self.history_rotary_pos_emb = self.rotary_pos_emb
                else:
                    self.history_rotary_pos_emb = RotaryEmbedding(history_dim_head)
        else:
            sinusoidal = self._build_sinusoidal_embeddings(N_patches, dim_latent)
            self.sinusoidal_positions = sinusoidal

        # projection to dim (dim_latent of decoder)
        self.to_latent = nn.Linear(dim_patch, dim_latent)
        # add class token as conditioning
        if self.use_class_conditioning:
            self.class_token = nn.Embedding(self.n_classes, dim_latent)
            self.null_condition_token = nn.Parameter(
                torch.randn(1, dim_latent) * (dim_latent ** -0.5)
            )
        else:
            self.register_parameter("class_token", None)
            self.register_parameter("null_condition_token", None)

        # trainable memory/prefix tokens in the history stream
        if n_memory_buffer_tokens > 0:
            self.memory_buffer_tokens = nn.Parameter(
                torch.randn(n_memory_buffer_tokens, dim_latent) * (dim_latent ** -0.5)
            )
        else:
            self.register_parameter("memory_buffer_tokens", None)

        # legacy query-side buffer/register tokens
        if n_buffer_tokens > 0:
            self.register_buffer(
                "buffer_tokens",
                torch.randn(n_buffer_tokens, dim_latent),
                persistent=False,
            )
        else:
            self.register_parameter("buffer_tokens", None)

        logit_sampling_cfg = logit_sampling or {}
        effective_logit_sampling_enabled = bool(
            logit_sampling_cfg.get("enabled", logit_sampling_enabled)
        )
        effective_logit_sampling_mean = float(
            logit_sampling_cfg.get("mean", logit_sampling_mean)
        )
        effective_logit_sampling_std = float(
            logit_sampling_cfg.get("std", logit_sampling_std)
        )
        uncertainty_head_cfg = uncertainty_head or {}
        effective_predict_uncertainty = bool(
            uncertainty_head_cfg.get("enabled", predict_uncertainty)
        )
        effective_uncertainty_logvar_min = float(
            uncertainty_head_cfg.get("logvar_min", uncertainty_logvar_min)
        )
        effective_uncertainty_logvar_max = float(
            uncertainty_head_cfg.get("logvar_max", uncertainty_logvar_max)
        )

        # diffusion loss module
        self.flow_head = diffusion_loss.FlowMatchLoss(target_channels=dim_patch, 
                              z_channels=dim_latent,
                              num_sampling_steps=num_diffusion_steps, 
                              depth=diffusion_depth, 
                              width=diffusion_width,
                              logit_sampling=effective_logit_sampling_enabled,
                              logit_mean=effective_logit_sampling_mean,
                              logit_std=effective_logit_sampling_std,
                              predict_uncertainty=effective_predict_uncertainty,
                              uncertainty_logvar_min=effective_uncertainty_logvar_min,
                              uncertainty_logvar_max=effective_uncertainty_logvar_max,
                              output_space=output_space)
        self.latent_mode = False
        self._vae_device = None

    def init_kv_cache(self) -> GeneratorKVCache:
        """Return KV caches compatible with this generator."""
        history_cache = self.history_encoder.init_cache() if self.history_encoder is not None else None
        decoder_cache = self.decoder.init_cache()
        return GeneratorKVCache(history=history_cache, decoder=decoder_cache)

    @staticmethod
    def _build_sinusoidal_embeddings(num_positions: int, dim: int) -> torch.Tensor:
        position = torch.arange(num_positions, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        embeddings = torch.zeros(num_positions, dim, dtype=torch.float32)
        embeddings[:, 0::2] = torch.sin(position * div_term)
        embeddings[:, 1::2] = torch.cos(position * div_term)
        return embeddings

    def _is_rope(self) -> bool:
        return self.positional_embedding == "rope"

    @staticmethod
    def _rope_positions_from_patch_indices(
        patch_indices: Tensor,
        valid_mask: Optional[Tensor],
        *,
        num_patches: int,
    ) -> Tensor:
        if patch_indices.ndim != 2:
            raise ValueError(
                f"patch_indices must have shape (B, L), got {tuple(patch_indices.shape)}."
            )
        if valid_mask is None:
            valid_mask = patch_indices >= 0
        valid_mask = valid_mask.to(device=patch_indices.device, dtype=torch.bool)
        safe_max = max(int(num_patches) - 1, 0)
        safe_idx = patch_indices.clamp(min=0, max=safe_max)
        pos = safe_idx + 1
        return torch.where(valid_mask, pos, torch.zeros_like(pos))

    def _rope_embedding_from_positions(
        self,
        positions: Optional[Tensor],
        *,
        rotary_module: Optional[RotaryEmbedding] = None,
    ) -> tuple[Tensor, Tensor] | None:
        if positions is None or positions.numel() == 0:
            return None
        if positions.ndim != 2:
            raise ValueError(
                f"RoPE positions must have shape (B, L), got {tuple(positions.shape)}."
            )
        rotary = self.rotary_pos_emb if rotary_module is None else rotary_module
        if rotary is None:
            raise RuntimeError("RoPE embeddings requested, but RotaryEmbedding is not initialized.")
        return rotary(positions)

    def _positional_lookup(self, indices: torch.Tensor) -> torch.Tensor:
        if self.positional_embedding == "rope":
            raise RuntimeError("RoPE mode does not use additive positional lookup.")
        if self.positional_embedding == "learned":
            return self.position_embeddings(indices)
        assert self.sinusoidal_positions is not None
        return self.sinusoidal_positions[indices]

    def _build_condition_tokens(
        self,
        condition: Optional[Tensor],
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        force_unconditional: bool = False,
    ) -> tuple[Optional[Tensor], int]:
        if not self.use_class_conditioning:
            return None, 0
        if self.class_token is None or self.null_condition_token is None:
            raise RuntimeError("Class-conditioning parameters are not initialized.")

        if force_unconditional:
            class_embed = self.null_condition_token.expand(batch_size, -1)
            return class_embed.to(dtype=dtype).unsqueeze(1), 1

        if condition is None:
            raise ValueError(
                "Class conditioning is enabled but no labels were provided."
            )

        cond = condition.to(device=device, dtype=torch.long).view(-1)
        if cond.shape[0] != batch_size:
            raise ValueError("Condition batch size mismatch.")
        if torch.any(cond < 0):
            raise ValueError("Class labels must be non-negative.")
        if self.n_classes > 0 and torch.any(cond >= self.n_classes):
            raise ValueError(
                f"Class labels must be in [0, {self.n_classes - 1}] for this model."
            )

        class_embed = self.class_token(cond)
        if self.training and self.label_drop_prob > 0.0:
            drop_mask = torch.rand(batch_size, device=device) < self.label_drop_prob
            if bool(drop_mask.any()):
                null_embed = self.null_condition_token.expand(batch_size, -1)
                class_embed = torch.where(
                    drop_mask.unsqueeze(-1), null_embed, class_embed
                )
        return class_embed.to(dtype=dtype).unsqueeze(1), 1

    def patchify(self, canvas, patch_size=None):
        """
        Args: Canvas of shape (B, C, H, W)
        Returns: Patches of shape (B, N_patches, patch_size*patch_size*C)

        Implementation detail: We internally rearrange to (B, H, W, C) to extract
        patches in spatial order, then flatten to (B, N_patches, dim_patch).
        """
        B, C, H, W = canvas.shape
        if patch_size is None:
            patch_size = self.patch_size
        assert H % patch_size == 0 and W % patch_size == 0, "Image dimensions must be divisible by patch size."
        h_patches = H // patch_size
        w_patches = W // patch_size
        # Move channels to the last axis so we can slice spatial patches easily: (B, H, W, C)
        canvas_bhwc = canvas.permute(0, 2, 3, 1).contiguous()
        patches = (
            canvas_bhwc.view(B, h_patches, patch_size, w_patches, patch_size, C)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
        )
        patches = patches.view(B, h_patches * w_patches, patch_size * patch_size * C)
        assert self.dim_patch == patches.shape[-1], "Patch dimension mismatch."
        return patches

    def scatter_to_canonical(self, permuted, permutation, mask: Optional[Tensor] = None):
        """Undo `sample_permutations` by scattering permuted patches back to spatial order.

        Args:
            permuted: (B, L, dim) patches in permuted order.
            permutation: (B, L) indices into canonical spatial order.
            mask: optional (B, L) bool indicating which positions are valid.
        """
        B, N, dim = permuted.shape
        canonical = permuted.new_zeros(B, self.N_patches, dim)
        if mask is None:
            valid = torch.ones_like(permutation, dtype=torch.bool)
        else:
            valid = mask.to(dtype=torch.bool, device=permuted.device)
        safe_perm = permutation.clamp(min=0)
        values = torch.where(valid.unsqueeze(-1), permuted, torch.zeros_like(permuted))
        canonical.scatter_(1, safe_perm.unsqueeze(-1).expand_as(permuted), values)
        return canonical
    
    def unpatchify(self, patches, patch_size, H, W):
        """
        Args: patches of shape (B, N_patches, patch_size*patch_size*C)
        Returns: canvas of shape (B, C, H, W)
        """
        B, N_patches, _ = patches.shape
        assert H % patch_size == 0 and W % patch_size == 0
        h_patches = H // patch_size
        w_patches = W // patch_size
        assert N_patches == h_patches * w_patches, "N_patches mismatch."

        C = patches.shape[-1] // (patch_size * patch_size)
        patches = patches.view(B, h_patches, w_patches, patch_size, patch_size, C)
        patches = patches.permute(0, 1, 3, 2, 4, 5).contiguous()
        canvas_bhwc = patches.view(B, H, W, C)
        # return canonical order B, C, H, W
        canvas_bchw = canvas_bhwc.permute(0, 3, 1, 2).contiguous()
        return canvas_bchw
    
    def canvas_to_latent(self, canvas, mask=None):
        """
        Args: Canvas of shape (B, C, H, W)
              mask: Optional mask of shape (B, N_patches) indicating which patches to include (0 = include/already generated, 1 = exclude/not generated)
        Returns: Patch latents of shape (B, N_patches, dim_latent)
        """
        patches = self.patchify(canvas, self.patch_size)  # (B, N_patches, patch_size*patch_size*C)
        if mask is not None:
            patches = patches[mask == 0].view(canvas.shape[0], -1, self.dim_patch)  # filter by mask
        patch_latents = self.to_latent(patches)  # (B, N_patches, dim_latent)
        return patch_latents

    def forward(
        self,
        history,
        history_idx,
        query_idx,
        condition,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        force_unconditional: bool = False,
        causal=True,
        cache: DecoderKVCache | GeneratorKVCache | None = None,
        return_attn: bool = False,
        return_train_loss: bool = False,
        target: Optional[Tensor] = None,
        deterministic_loss: bool = False,
        return_per_sample: bool = False,
        return_per_step: bool = False,
        loss_mask: Optional[Tensor] = None,
    ):
        """
        Args:
            history: (B, L, dim_patch) current history of generated patches or
                     (B, L, dim_latent) when latents are provided directly.
            history_idx:   (B, L) position idxes of known patches
            query_idx:     (B, L) position idxes of patches to generate
            condition: optional class labels (ignored if classifier-free)
            return_attn: when True, also return attention intermediates for analysis.
        """
        if history_mask is None:
            history_mask = torch.ones(history.shape[0], history.shape[1], device=history.device, dtype=torch.bool)
        else:
            history_mask = history_mask.to(device=history.device, dtype=torch.bool)
        if return_train_loss:
            if return_attn:
                raise ValueError(
                    "return_attn is not supported when return_train_loss=True."
                )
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
                history_is_latent=history_is_latent,
                return_per_sample=return_per_sample,
                return_per_step=return_per_step,
                loss_mask=loss_mask,
            )

        # encode history to latent space
        history_len = history.size(1)
        if history_len == 0:
            history_latents = history.new_empty(history.size(0), 0, self.dim_latent)
        else:
            feat_dim = history.size(-1)
            if feat_dim != self.dim_patch and feat_dim != self.dim_latent:
                raise ValueError(
                    f"Unsupported history feature dimension {feat_dim}. "
                    f"Expected dim_patch={self.dim_patch} or dim_latent={self.dim_latent}."
                )
            if self.dim_patch == self.dim_latent:
                if history_is_latent is False:
                    history_latents = self.to_latent(history)
                else:
                    history_latents = history
            elif feat_dim == self.dim_patch:
                history_latents = self.to_latent(history)
            else:
                history_latents = history
        # add positional embeddings
        if history_idx.shape[1] != history_latents.shape[1]:
            raise ValueError("history_idx length must match history sequence length.")

        safe_history_idx = history_idx.clamp(min=0)
        history_patch_positions = None
        if self._is_rope():
            history_patch_positions = self._rope_positions_from_patch_indices(
                history_idx,
                history_mask,
                num_patches=int(self.N_patches),
            )
            history = history_latents
        else:
            if safe_history_idx.numel():
                history_pos_embeddings = self._positional_lookup(safe_history_idx)
                history = history_latents + history_pos_embeddings
            else:
                history = history_latents
        history_mask_for_ranks = history_mask
        # mask out padded history entries when provided
        history = torch.where(history_mask.unsqueeze(-1), history, torch.zeros_like(history))
        # prepend trainable memory tokens to the history stream if enabled
        n_memory = 0
        if self.memory_buffer_tokens is not None:
            n_memory = self.memory_buffer_tokens.shape[0]
            memory_tokens = self.memory_buffer_tokens.unsqueeze(0).expand(history.shape[0], -1, -1)
            history = torch.cat([memory_tokens, history], dim=1)
            memory_mask = torch.ones(
                history.shape[0],
                n_memory,
                device=history.device,
                dtype=torch.bool,
            )
            history_mask = torch.cat([memory_mask, history_mask], dim=1)
            if self._is_rope():
                memory_positions = torch.zeros(
                    history.shape[0],
                    n_memory,
                    device=history.device,
                    dtype=history_idx.dtype,
                )
                history_patch_positions = torch.cat([memory_positions, history_patch_positions], dim=1)
        query_mask = query_idx >= 0
        safe_query_idx = query_idx.clamp(min=0)
        query_patch_positions = None
        if self._is_rope():
            if self.query_token is None:
                raise RuntimeError("RoPE mode requires query_token to be initialized.")
            query_embeddings = self.query_token.expand(history.shape[0], query_idx.shape[1], -1)
            query_embeddings = torch.where(
                query_mask.unsqueeze(-1), query_embeddings, torch.zeros_like(query_embeddings)
            )
            query_patch_positions = self._rope_positions_from_patch_indices(
                query_idx,
                query_mask,
                num_patches=int(self.N_patches),
            )
        else:
            query_embeddings = self._positional_lookup(safe_query_idx)

        history_cache = None
        decoder_cache = None
        cached_random_start_token = None
        if isinstance(cache, GeneratorKVCache):
            history_cache = cache.history
            decoder_cache = cache.decoder
            cached_random_start_token = cache.random_start_token
        else:
            decoder_cache = cache

        # prepend conditioning tokens (class token and/or random rollout token)
        B = history.shape[0]
        condition_tokens, n_cond = self._build_condition_tokens(
            condition,
            batch_size=B,
            device=history.device,
            dtype=history.dtype,
            force_unconditional=force_unconditional,
        )
        conditioning_tokens: list[Tensor] = []
        if condition_tokens is not None:
            conditioning_tokens.append(condition_tokens)
        if self.use_random_start_token:
            random_start_token = cached_random_start_token
            if random_start_token is None or random_start_token.shape[:2] != (B, 1):
                random_start_token = torch.randn(
                    B,
                    1,
                    self.dim_latent,
                    device=history.device,
                    dtype=history.dtype,
                )
            else:
                random_start_token = random_start_token.to(
                    device=history.device,
                    dtype=history.dtype,
                )
            if random_start_token.shape[-1] != self.dim_latent:
                raise ValueError(
                    "random_start_token has an unexpected feature dimension "
                    f"{random_start_token.shape[-1]} (expected {self.dim_latent})."
                )
            conditioning_tokens.append(random_start_token)
            if isinstance(cache, GeneratorKVCache):
                cache.random_start_token = random_start_token

        if conditioning_tokens:
            cond_tokens = torch.cat(conditioning_tokens, dim=1)
            n_cond = cond_tokens.shape[1]
            history = torch.cat([cond_tokens, history], dim=1)
            context_mask = torch.cat(
                [
                    torch.ones(B, n_cond, device=history.device, dtype=torch.bool),
                    history_mask,
                ],
                dim=1,
            )
        else:
            n_cond = 0
            context_mask = history_mask

        decoder_rotary_pos_emb = None
        context_rotary_pos_emb = None
        history_rotary_pos_emb = None
        if self._is_rope():
            context_positions = history_patch_positions
            if n_cond > 0:
                special = torch.zeros(
                    B, n_cond, device=history.device, dtype=history_idx.dtype
                )
                context_positions = torch.cat([special, context_positions], dim=1)
            context_rotary_pos_emb = self._rope_embedding_from_positions(context_positions)
            history_rotary_pos_emb = self._rope_embedding_from_positions(
                context_positions,
                rotary_module=self.history_rotary_pos_emb,
            )

        # add buffer tokens to query if enabled
        n_buffer = 0
        if self.buffer_tokens is not None:
            n_buffer = self.buffer_tokens.shape[0]
            buffer_tokens = self.buffer_tokens.unsqueeze(0).expand(B, -1, -1)  # (B, n_buffer, dim_latent)
            query_embeddings = torch.cat([buffer_tokens, query_embeddings], dim=1)  # (B, N_patches + n_buffer, dim_latent)
            if self._is_rope():
                buffer_positions = torch.zeros(
                    B, n_buffer, device=history.device, dtype=history_idx.dtype
                )
                query_patch_positions = torch.cat(
                    [buffer_positions, query_patch_positions],
                    dim=1,
                )
        if self._is_rope():
            decoder_rotary_pos_emb = self._rope_embedding_from_positions(query_patch_positions)

        if self.history_encoder is not None and history.shape[1] > 0:
            history, _ = self.history_encoder(
                x=history,
                attn_mask=None,
                mask=context_mask,
                rotary_pos_emb=history_rotary_pos_emb,
                return_attn=False,
                cache=history_cache,
            )

        # prepare query embeddings (x)
        # (B, N_patches, dim_latent)
        # build permutation-causal mask to block self-attends
        B, q_len, _ = query_embeddings.shape
        context_len = history.shape[1]
        device = history.device
        if causal:
            num_patches = int(self.N_patches)
            sentinel = num_patches
            valid_history = history_mask_for_ranks if history_mask_for_ranks is not None else history_idx >= 0
            safe_history_idx = history_idx.clamp(min=0, max=num_patches - 1)
            safe_history_idx = torch.where(
                valid_history,
                safe_history_idx,
                torch.full_like(safe_history_idx, sentinel),
            )
            rank_table = history_idx.new_full((B, num_patches + 1), history_len)
            if history_len > 0:
                history_positions = torch.arange(history_len, device=device).unsqueeze(0).expand(B, -1)
                rank_table.scatter_(1, safe_history_idx, history_positions)
            rank_table[:, sentinel] = history_len

            query_valid = query_idx >= 0
            safe_query_idx = query_idx.clamp(min=0, max=num_patches - 1)
            safe_query_idx = torch.where(
                query_valid,
                safe_query_idx,
                torch.full_like(safe_query_idx, sentinel),
            )
            query_rank = rank_table.gather(1, safe_query_idx)
            if self.buffer_tokens is not None:
                buffer_rank = query_rank.new_full((B, n_buffer), history_len)
                query_rank = torch.cat([buffer_rank, query_rank], dim=1)

            hist_ranks = torch.arange(history_len, device=device, dtype=query_rank.dtype)
            prefix_len = n_cond + n_memory
            if prefix_len > 0:
                prefix_ranks = query_rank.new_full((prefix_len,), -1)
                context_ranks = torch.cat([prefix_ranks, hist_ranks], dim=0)
            else:
                context_ranks = hist_ranks

            base_mask = context_ranks.unsqueeze(0).unsqueeze(0) < query_rank.unsqueeze(-1)
            attn_mask = base_mask.unsqueeze(1)  # (B, 1, q, k)
        else:
            attn_mask = None
        # decode
        decoder_out, attn_info = self.decoder(
            x=query_embeddings,
            context=history,
            attn_mask=attn_mask,
            context_mask=context_mask,
            rotary_pos_emb=decoder_rotary_pos_emb,
            context_rotary_pos_emb=context_rotary_pos_emb,
            return_attn=return_attn,
            cache=decoder_cache,
        )  # (B, N_patches, dim_latent)
        # remove buffer tokens from output if present
        if self.buffer_tokens is not None:
            decoder_out = decoder_out[:, n_buffer:, :]  # (B, N_patches, dim_latent)

        return (decoder_out, attn_info) if return_attn else decoder_out
        
    def train_step(
        self,
        history,
        history_idx,
        query_idx,
        condition,
        target,
        deterministic_loss=False,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        return_per_sample: bool = False,
        return_per_step: bool = False,
        loss_mask: Optional[Tensor] = None,
    ):
        """
        Compute the diffusion loss for the given inputs.
        Args:
            history: (B, L, dim_patch) current history of generated patches
            history_idx:   (B, L) position idxes of known patches
            query_idx:     (B, L) position idxes of patches to generate
            condition: optional class labels (ignored if classifier-free)
        Returns:
            loss: diffusion loss
        """
        # check if teacher forcing is used and then set causal to True
        if history.shape[1] == query_idx.shape[1]:
            causal = True
        else:
            causal = False
        use_guidance_pair = bool(
            isinstance(self.flow_head, diffusion_loss.MeanFlowLoss)
            and getattr(self.flow_head, "guidance_enabled", False)
            and self.use_class_conditioning
            and condition is not None
        )
        if use_guidance_pair:
            decoder_out_cond = self.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=False,
                causal=causal,
            )  # (B, N_patches, dim_latent)
            decoder_out_uncond = self.forward(
                history,
                history_idx,
                query_idx,
                None,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=True,
                causal=causal,
            )  # (B, N_patches, dim_latent)
            target = target.reshape(-1, self.dim_patch)
            decoder_out = torch.cat(
                [
                    decoder_out_cond.reshape(-1, self.dim_latent),
                    decoder_out_uncond.reshape(-1, self.dim_latent),
                ],
                dim=0,
            )
            target = torch.cat([target, target], dim=0)
        else:
            decoder_out = self.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                causal=causal
            )  # (B, N_patches, dim_latent)
            # put sequence in batch dimension for diffusion loss
            target = target.reshape(-1, self.dim_patch)  # (B * N_patches, dim_patch)
            decoder_out = decoder_out.reshape(-1, self.dim_latent)  # (B * N_patches, dim_latent)
        # compute diffusion loss with optional micro-batching over diffusion_batch_mul
        reduction = "none" if (return_per_sample or return_per_step or loss_mask is not None) else "mean"
        batch_mul = int(self.diffusion_batch_mul)
        head_kwargs = {"guidance_pair": True} if use_guidance_pair else {}
        if batch_mul <= 1:
            loss = self.flow_head(
                target=target,
                z=decoder_out,
                loss_weight=None,
                deterministic=deterministic_loss,
                reduction=reduction,
                **head_kwargs,
            )
        else:
            target_rep = target.repeat(batch_mul, 1)
            z_rep = decoder_out.repeat(batch_mul, 1)
            loss = self.flow_head(
                target=target_rep,
                z=z_rep,
                loss_weight=None,
                deterministic=deterministic_loss,
                reduction=reduction,
                **head_kwargs,
            )
            if reduction == "none":
                loss = loss.view(batch_mul, -1).mean(dim=0)
        if not (return_per_sample or return_per_step or loss_mask is not None):
            return loss
        batch_size = history.shape[0]
        if query_idx.dim() > 1:
            query_len = query_idx.shape[1]
        else:
            query_len = 1
        loss = loss.view(batch_size, query_len)
        if loss_mask is not None:
            mask = loss_mask.to(device=loss.device)
            if mask.dtype != loss.dtype:
                mask = mask.to(dtype=loss.dtype)
            loss = loss * mask
        if return_per_step:
            return loss
        if loss_mask is None:
            return loss.mean(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return loss.sum(dim=1) / denom
    
    def generate(
        self,
        history,
        history_idx,
        query_idx,
        condition,
        cfg_scale: float = 1.0,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        cache: DecoderKVCache | GeneratorKVCache | None = None,
        return_attn: bool = False,
        return_log_prob: bool = False,
        log_prob_target: Optional[Tensor] = None,
        log_prob_use_jacfwd: bool = True,
        log_prob_noise: Optional[Tensor] = None,
        divergence_method: str = "exact",
        hutchinson_noise_type: str = "rademacher",
        hutchinson_samples: int = 1,
        log_prob_compile: bool = False,
    ):
        """
        Generate the next patch conditioning vectors.
        Args:
            history: (B, L, dim_patch) current history of generated patches
            history_idx:   (B, L) position idxes of known patches
            query_idx:     (B, 1) position idxes of patches to generate
            condition: optional class labels (ignored if classifier-free)
            cache: optional decoder KV cache for incremental generation.
            return_attn: when True, also return attention intermediates from the decoder.
            return_log_prob: when True, also return log probabilities
            log_prob_target: optional target patches (B, N, dim_patch) for log_prob evaluation
            log_prob_use_jacfwd: use jacfwd for exact divergence (only if divergence_method="exact")
            log_prob_noise: optional noise tensor for sampling (B, N, dim_patch) or (B*N, dim_patch)
            divergence_method: "exact" or "hutchinson" for divergence computation
            hutchinson_noise_type: "rademacher" or "gaussian" (only if divergence_method="hutchinson")
            hutchinson_samples: number of samples for Hutchinson estimator (only if divergence_method="hutchinson")
            log_prob_compile: when True, call torch.compile'd sample_with_log_prob
        Returns:
            sampled_patch: (B, N_patches, dim_patch) generated patches
        """
        if cfg_scale <= 0.0:
            raise ValueError("cfg_scale must be > 0.")
        if cfg_scale != 1.0 and return_log_prob:
            raise ValueError("return_log_prob is only supported with cfg_scale=1.0.")

        use_cfg = cfg_scale != 1.0
        if use_cfg and not self.use_class_conditioning:
            raise ValueError("cfg_scale != 1.0 requires class conditioning to be enabled.")
        if use_cfg and condition is None:
            raise ValueError("cfg_scale != 1.0 requires class labels for conditional sampling.")

        if use_cfg:
            cfg_cache = (
                GeneratorKVCache(history=None, decoder=None)
                if self.use_random_start_token
                else None
            )
            cond_forward = self.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=False,
                causal=False,
                cache=cfg_cache,
                return_attn=return_attn,
            )
            if return_attn:
                decoder_out_cond, attn_intermediates = cond_forward
            else:
                decoder_out_cond = cond_forward
                attn_intermediates = None

            decoder_out_uncond = self.forward(
                history,
                history_idx,
                query_idx,
                condition=None,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=True,
                causal=False,
                cache=cfg_cache,
                return_attn=False,
            )

            cond_flat = decoder_out_cond.reshape(-1, self.dim_latent)
            uncond_flat = decoder_out_uncond.reshape(-1, self.dim_latent)
            decoder_out = torch.cat([cond_flat, uncond_flat], dim=0)
        else:
            decoder_forward = self.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=False,
                causal=False,
                cache=cache,
                return_attn=return_attn,
            )
            if return_attn:
                decoder_out, attn_intermediates = decoder_forward
            else:
                decoder_out = decoder_forward
                attn_intermediates = None
            decoder_out = decoder_out.reshape(-1, self.dim_latent)  # (B * N_patches, dim_latent)

        if log_prob_target is not None and not return_log_prob:
            raise ValueError("log_prob_target requires return_log_prob=True.")
        if return_log_prob:
            if log_prob_target is None:
                noise_flat = None
                if log_prob_noise is not None:
                    query_len = query_idx.shape[1] if query_idx.dim() > 1 else 1
                    batch_size = decoder_out.shape[0] // query_len
                    if log_prob_noise.dim() == 3:
                        if log_prob_noise.shape[:2] != (batch_size, query_len):
                            raise ValueError("log_prob_noise batch or sequence length mismatch.")
                        noise_flat = log_prob_noise.view(-1, self.dim_patch)
                    elif log_prob_noise.dim() == 2:
                        noise_flat = log_prob_noise
                    else:
                        raise ValueError("log_prob_noise must have shape (B, N, dim_patch) or (B*N, dim_patch).")
                    if noise_flat.shape[-1] != self.dim_patch:
                        raise ValueError("log_prob_noise has an unexpected patch dimension.")
                    if noise_flat.shape[0] != decoder_out.shape[0]:
                        raise ValueError("log_prob_noise batch size does not match decoder output.")
                sample_fn = (
                    self.flow_head.sample_with_log_prob_compiled
                    if log_prob_compile
                    else self.flow_head.sample_with_log_prob
                )
                sampled_patch, log_prob = sample_fn(
                    z=decoder_out,
                    cfg=cfg_scale,
                    use_jacfwd=log_prob_use_jacfwd,
                    divergence_method=divergence_method,
                    hutchinson_noise_type=hutchinson_noise_type,
                    hutchinson_samples=hutchinson_samples,
                    noise=noise_flat,
                )
            else:
                if log_prob_target.dim() == 3:
                    if log_prob_target.shape[1] != query_idx.shape[1]:
                        raise ValueError("log_prob_target sequence length mismatch.")
                    target_flat = log_prob_target.view(-1, self.dim_patch)
                elif log_prob_target.dim() == 2:
                    target_flat = log_prob_target
                else:
                    raise ValueError("log_prob_target must have shape (B, N, dim_patch) or (B*N, dim_patch).")
                if target_flat.shape[-1] != self.dim_patch:
                    raise ValueError("log_prob_target has an unexpected patch dimension.")
                if target_flat.shape[0] != decoder_out.shape[0]:
                    raise ValueError("log_prob_target batch size does not match decoder output.")
                sampled_patch = self.flow_head.sample(
                    z=decoder_out,
                    cfg=cfg_scale,
                )
                log_prob_fn = (
                    self.flow_head.log_prob_compiled
                    if log_prob_compile
                    else self.flow_head.log_prob
                )
                log_prob = log_prob_fn(
                    x=target_flat,
                    z=decoder_out,
                    use_jacfwd=log_prob_use_jacfwd,
                    divergence_method=divergence_method,
                    hutchinson_noise_type=hutchinson_noise_type,
                    hutchinson_samples=hutchinson_samples,
                )
        else:
            sampled_patch = self.flow_head.sample(
                z=decoder_out,
                cfg=cfg_scale
            )  # (B * N_patches, dim_patch)
            if use_cfg:
                sampled_patch = sampled_patch[: sampled_patch.shape[0] // 2]
        sampled_patch = sampled_patch.view(-1, query_idx.shape[1], self.dim_patch)  # (B, N_patches, dim_patch)
        sampled_patch_latent = self.to_latent(sampled_patch)  # (B, N_patches, dim_latent)
        if return_attn:
            if return_log_prob:
                log_prob = log_prob.view(-1, query_idx.shape[1])
                return sampled_patch, sampled_patch_latent, log_prob, attn_intermediates
            return sampled_patch, sampled_patch_latent, attn_intermediates
        if return_log_prob:
            log_prob = log_prob.view(-1, query_idx.shape[1])
            return sampled_patch, sampled_patch_latent, log_prob
        return sampled_patch, sampled_patch_latent

    
class CausalSequenceGenerator(ArbitraryOrderGenerator):
    """
    Generator that models history-history interactions with a causal self-attention sequence.

    Tokens are ordered as:
    [class token?][random start token?][memory tokens?][history tokens][buffer tokens?][query tokens].
    """

    def init_kv_cache(self) -> GeneratorKVCache | None:
        """No KV reuse, but keep rollout-scoped random conditioning token when enabled."""
        if self.use_random_start_token:
            return GeneratorKVCache(history=None, decoder=None)
        return None

    def forward(
        self,
        history,
        history_idx,
        query_idx,
        condition,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        force_unconditional: bool = False,
        causal: bool = True,
        cache: DecoderKVCache | GeneratorKVCache | None = None,
        return_attn: bool = False,
        return_train_loss: bool = False,
        target: Optional[Tensor] = None,
        deterministic_loss: bool = False,
        return_per_sample: bool = False,
        return_per_step: bool = False,
        loss_mask: Optional[Tensor] = None,
    ):
        """
        Args:
            history: (B, L, dim_patch) current history of generated patches or
                     (B, L, dim_latent) when latents are provided directly.
            history_idx:   (B, L) position idxes of known patches
            query_idx:     (B, Q) position idxes of patches to generate
            condition: optional class labels (ignored if classifier-free)
            return_attn: when True, also return attention intermediates for analysis.
        """
        if history_mask is None:
            history_mask = torch.ones(history.shape[0], history.shape[1], device=history.device, dtype=torch.bool)
        else:
            history_mask = history_mask.to(device=history.device, dtype=torch.bool)
        if return_train_loss:
            if return_attn:
                raise ValueError(
                    "return_attn is not supported when return_train_loss=True."
                )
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
                history_is_latent=history_is_latent,
                return_per_sample=return_per_sample,
                return_per_step=return_per_step,
                loss_mask=loss_mask,
            )

        if query_idx.dim() == 1:
            query_idx = query_idx.unsqueeze(1)

        # encode history to latent space
        history_len = history.size(1)
        if history_len == 0:
            history_latents = history.new_empty(history.size(0), 0, self.dim_latent)
        else:
            feat_dim = history.size(-1)
            if feat_dim != self.dim_patch and feat_dim != self.dim_latent:
                raise ValueError(
                    f"Unsupported history feature dimension {feat_dim}. "
                    f"Expected dim_patch={self.dim_patch} or dim_latent={self.dim_latent}."
                )
            if self.dim_patch == self.dim_latent:
                if history_is_latent is False:
                    history_latents = self.to_latent(history)
                else:
                    history_latents = history
            elif feat_dim == self.dim_patch:
                history_latents = self.to_latent(history)
            else:
                history_latents = history
        # add positional embeddings to history
        if history_idx.shape[1] != history_latents.shape[1]:
            raise ValueError("history_idx length must match history sequence length.")

        B = history.shape[0]
        safe_history_idx = history_idx.clamp(min=0)
        history_patch_positions = None
        if self._is_rope():
            history_patch_positions = self._rope_positions_from_patch_indices(
                history_idx,
                history_mask,
                num_patches=int(self.N_patches),
            )
            history_tokens = history_latents
        else:
            if safe_history_idx.numel():
                history_pos_embeddings = self._positional_lookup(safe_history_idx)
                history_tokens = history_latents + history_pos_embeddings
            else:
                history_tokens = history_latents
        history_tokens = torch.where(history_mask.unsqueeze(-1), history_tokens, torch.zeros_like(history_tokens))

        # build query embeddings (positional only)
        query_mask = query_idx >= 0
        safe_query_idx = query_idx.clamp(min=0)
        query_patch_positions = None
        if self._is_rope():
            if self.query_token is None:
                raise RuntimeError("RoPE mode requires query_token to be initialized.")
            query_tokens = self.query_token.expand(B, query_idx.shape[1], -1)
            query_tokens = torch.where(query_mask.unsqueeze(-1), query_tokens, torch.zeros_like(query_tokens))
            query_patch_positions = self._rope_positions_from_patch_indices(
                query_idx,
                query_mask,
                num_patches=int(self.N_patches),
            )
        else:
            query_pos_embeddings = self._positional_lookup(safe_query_idx)
            query_tokens = torch.where(
                query_mask.unsqueeze(-1), query_pos_embeddings, torch.zeros_like(query_pos_embeddings)
            )

        cached_random_start_token = cache.random_start_token if isinstance(cache, GeneratorKVCache) else None

        # conditioning tokens (class token and/or random rollout token)
        tokens = []
        token_mask = []
        condition_tokens, n_cond = self._build_condition_tokens(
            condition,
            batch_size=B,
            device=history.device,
            dtype=history.dtype,
            force_unconditional=force_unconditional,
        )
        cond_tokens: list[Tensor] = []
        if condition_tokens is not None:
            cond_tokens.append(condition_tokens)
        if self.use_random_start_token:
            random_start_token = cached_random_start_token
            if random_start_token is None or random_start_token.shape[:2] != (B, 1):
                random_start_token = torch.randn(
                    B,
                    1,
                    self.dim_latent,
                    device=history.device,
                    dtype=history_tokens.dtype,
                )
            else:
                random_start_token = random_start_token.to(
                    device=history.device,
                    dtype=history_tokens.dtype,
                )
            if random_start_token.shape[-1] != self.dim_latent:
                raise ValueError(
                    "random_start_token has an unexpected feature dimension "
                    f"{random_start_token.shape[-1]} (expected {self.dim_latent})."
                )
            cond_tokens.append(random_start_token)
            if isinstance(cache, GeneratorKVCache):
                cache.random_start_token = random_start_token

        n_cond = 0
        if cond_tokens:
            cond_cat = torch.cat(cond_tokens, dim=1)
            n_cond = cond_cat.shape[1]
            tokens.append(cond_cat)
            token_mask.append(torch.ones(B, n_cond, device=history.device, dtype=torch.bool))

        # trainable memory tokens in history stream (optional)
        n_memory = 0
        if self.memory_buffer_tokens is not None:
            n_memory = self.memory_buffer_tokens.shape[0]
            memory_tokens = self.memory_buffer_tokens.unsqueeze(0).expand(B, -1, -1)
            tokens.append(memory_tokens)
            token_mask.append(torch.ones(B, n_memory, device=history.device, dtype=torch.bool))

        tokens.append(history_tokens)
        token_mask.append(history_mask)

        # buffer tokens (optional)
        n_buffer = 0
        if self.buffer_tokens is not None:
            n_buffer = self.buffer_tokens.shape[0]
            buffer_tokens = self.buffer_tokens.unsqueeze(0).expand(B, -1, -1)
            tokens.append(buffer_tokens)
            token_mask.append(torch.ones(B, n_buffer, device=history.device, dtype=torch.bool))

        tokens.append(query_tokens)
        token_mask.append(query_mask)

        tokens_cat = torch.cat(tokens, dim=1)
        token_mask_cat = torch.cat(token_mask, dim=1)
        rotary_pos_emb = None
        if self._is_rope():
            token_positions = []
            if n_cond > 0:
                token_positions.append(
                    torch.zeros(B, n_cond, device=history.device, dtype=history_idx.dtype)
                )
            if n_memory > 0:
                token_positions.append(
                    torch.zeros(B, n_memory, device=history.device, dtype=history_idx.dtype)
                )
            token_positions.append(history_patch_positions)
            if n_buffer > 0:
                token_positions.append(
                    torch.zeros(B, n_buffer, device=history.device, dtype=history_idx.dtype)
                )
            token_positions.append(query_patch_positions)
            rotary_pos_emb = self._rope_embedding_from_positions(
                torch.cat(token_positions, dim=1)
            )

        attn_mask = None
        if causal:
            seq_len = tokens_cat.size(1)
            allowed = torch.tril(torch.ones(seq_len, seq_len, device=history.device, dtype=torch.bool))
            attn_mask = allowed.unsqueeze(0).unsqueeze(0).expand(B, -1, -1, -1)

        decoder_out, attn_info = self.decoder(
            x=tokens_cat,
            attn_mask=attn_mask,
            mask=token_mask_cat,
            rotary_pos_emb=rotary_pos_emb,
            return_attn=return_attn,
        )

        # slice out query outputs (exclude buffer tokens)
        query_start = n_cond + n_memory + history_len + n_buffer
        query_end = query_start + query_tokens.shape[1]
        decoder_out = decoder_out[:, query_start:query_end, :]

        return (decoder_out, attn_info) if return_attn else decoder_out

    def train_step(
        self,
        history,
        history_idx,
        query_idx,
        condition,
        target,
        deterministic_loss=False,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        return_per_sample: bool = False,
        return_per_step: bool = False,
        loss_mask: Optional[Tensor] = None,
    ):
        """
        Compute the diffusion loss for the given inputs.
        Args:
            history: (B, L, dim_patch) current history of generated patches
            history_idx:   (B, L) position idxes of known patches
            query_idx:     (B, L) position idxes of patches to generate
            condition: optional class labels (ignored if classifier-free)
        Returns:
            loss: diffusion loss
        """
        use_guidance_pair = bool(
            isinstance(self.flow_head, diffusion_loss.MeanFlowLoss)
            and getattr(self.flow_head, "guidance_enabled", False)
            and self.use_class_conditioning
            and condition is not None
        )
        if use_guidance_pair:
            decoder_out_cond = self.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=False,
                causal=True,
            )
            decoder_out_uncond = self.forward(
                history,
                history_idx,
                query_idx,
                None,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=True,
                causal=True,
            )
            target = target.reshape(-1, self.dim_patch)
            decoder_out = torch.cat(
                [
                    decoder_out_cond.reshape(-1, self.dim_latent),
                    decoder_out_uncond.reshape(-1, self.dim_latent),
                ],
                dim=0,
            )
            target = torch.cat([target, target], dim=0)
        else:
            decoder_out = self.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                causal=True,
            )  # (B, N_patches, dim_latent)
            # put sequence in batch dimension for diffusion loss
            target = target.reshape(-1, self.dim_patch)  # (B * N_patches, dim_patch)
            decoder_out = decoder_out.reshape(-1, self.dim_latent)  # (B * N_patches, dim_latent)
        # compute diffusion loss with optional micro-batching over diffusion_batch_mul
        reduction = "none" if (return_per_sample or return_per_step or loss_mask is not None) else "mean"
        batch_mul = int(self.diffusion_batch_mul)
        head_kwargs = {"guidance_pair": True} if use_guidance_pair else {}
        if batch_mul <= 1:
            loss = self.flow_head(
                target=target,
                z=decoder_out,
                loss_weight=None,
                deterministic=deterministic_loss,
                reduction=reduction,
                **head_kwargs,
            )
        else:
            target_rep = target.repeat(batch_mul, 1)
            z_rep = decoder_out.repeat(batch_mul, 1)
            loss = self.flow_head(
                target=target_rep,
                z=z_rep,
                loss_weight=None,
                deterministic=deterministic_loss,
                reduction=reduction,
                **head_kwargs,
            )
            if reduction == "none":
                loss = loss.view(batch_mul, -1).mean(dim=0)
        if not (return_per_sample or return_per_step or loss_mask is not None):
            return loss
        batch_size = history.shape[0]
        if query_idx.dim() > 1:
            query_len = query_idx.shape[1]
        else:
            query_len = 1
        loss = loss.view(batch_size, query_len)
        if loss_mask is not None:
            mask = loss_mask.to(device=loss.device)
            if mask.dtype != loss.dtype:
                mask = mask.to(dtype=loss.dtype)
            loss = loss * mask
        if return_per_step:
            return loss
        if loss_mask is None:
            return loss.mean(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return loss.sum(dim=1) / denom

    def generate(
        self,
        history,
        history_idx,
        query_idx,
        condition,
        cfg_scale: float = 1.0,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        cache: DecoderKVCache | GeneratorKVCache | None = None,
        return_attn: bool = False,
        return_log_prob: bool = False,
        log_prob_target: Optional[Tensor] = None,
        log_prob_use_jacfwd: bool = True,
        log_prob_noise: Optional[Tensor] = None,
        divergence_method: str = "exact",
        hutchinson_noise_type: str = "rademacher",
        hutchinson_samples: int = 1,
        log_prob_compile: bool = False,
    ):
        """
        Generate the next patch conditioning vectors.
        Args:
            history: (B, L, dim_patch) current history of generated patches
            history_idx:   (B, L) position idxes of known patches
            query_idx:     (B, 1) position idxes of patches to generate
            condition: optional class labels (ignored if classifier-free)
            cache: optional decoder KV cache for incremental generation.
            return_attn: when True, also return attention intermediates from the decoder.
            return_log_prob: when True, also return log probabilities
            log_prob_target: optional target patches (B, N, dim_patch) for log_prob evaluation
            log_prob_use_jacfwd: use jacfwd for exact divergence (only if divergence_method="exact")
            log_prob_noise: optional noise tensor for sampling (B, N, dim_patch) or (B*N, dim_patch)
            divergence_method: "exact" or "hutchinson" for divergence computation
            hutchinson_noise_type: "rademacher" or "gaussian" (only if divergence_method="hutchinson")
            hutchinson_samples: number of samples for Hutchinson estimator (only if divergence_method="hutchinson")
            log_prob_compile: when True, call torch.compile'd sample_with_log_prob
        Returns:
            sampled_patch: (B, N_patches, dim_patch) generated patches
        """
        if cfg_scale <= 0.0:
            raise ValueError("cfg_scale must be > 0.")
        if cfg_scale != 1.0 and return_log_prob:
            raise ValueError("return_log_prob is only supported with cfg_scale=1.0.")

        use_cfg = cfg_scale != 1.0
        if use_cfg and not self.use_class_conditioning:
            raise ValueError("cfg_scale != 1.0 requires class conditioning to be enabled.")
        if use_cfg and condition is None:
            raise ValueError("cfg_scale != 1.0 requires class labels for conditional sampling.")

        if use_cfg:
            cfg_cache = (
                GeneratorKVCache(history=None, decoder=None)
                if self.use_random_start_token
                else None
            )
            cond_forward = self.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=False,
                causal=True,
                cache=cfg_cache,
                return_attn=return_attn,
            )
            if return_attn:
                decoder_out_cond, attn_intermediates = cond_forward
            else:
                decoder_out_cond = cond_forward
                attn_intermediates = None

            decoder_out_uncond = self.forward(
                history,
                history_idx,
                query_idx,
                condition=None,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=True,
                causal=True,
                cache=cfg_cache,
                return_attn=False,
            )
            cond_flat = decoder_out_cond.reshape(-1, self.dim_latent)
            uncond_flat = decoder_out_uncond.reshape(-1, self.dim_latent)
            decoder_out = torch.cat([cond_flat, uncond_flat], dim=0)
        else:
            decoder_forward = self.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                history_is_latent=history_is_latent,
                force_unconditional=False,
                causal=True,
                cache=cache,
                return_attn=return_attn,
            )
            if return_attn:
                decoder_out, attn_intermediates = decoder_forward
            else:
                decoder_out = decoder_forward
                attn_intermediates = None
            decoder_out = decoder_out.reshape(-1, self.dim_latent)  # (B * N_patches, dim_latent)
        if return_log_prob or log_prob_target is not None:
            if log_prob_target is None:
                raise ValueError("log_prob_target must be provided when return_log_prob is True.")
            if log_prob_target.dim() == 3:
                if log_prob_target.shape[1] != query_idx.shape[1]:
                    raise ValueError("log_prob_target sequence length mismatch.")
                target_flat = log_prob_target.view(-1, self.dim_patch)
            elif log_prob_target.dim() == 2:
                target_flat = log_prob_target
            else:
                raise ValueError("log_prob_target must have shape (B, N, dim_patch) or (B*N, dim_patch).")
            if target_flat.shape[-1] != self.dim_patch:
                raise ValueError("log_prob_target has an unexpected patch dimension.")
            if target_flat.shape[0] != decoder_out.shape[0]:
                raise ValueError("log_prob_target batch size does not match decoder output.")
            sampled_patch = self.flow_head.sample(
                z=decoder_out,
                cfg=cfg_scale,
            )
            log_prob_fn = (
                self.flow_head.log_prob_compiled
                if log_prob_compile
                else self.flow_head.log_prob
            )
            log_prob = log_prob_fn(
                x=target_flat,
                z=decoder_out,
                use_jacfwd=log_prob_use_jacfwd,
                divergence_method=divergence_method,
                hutchinson_noise_type=hutchinson_noise_type,
                hutchinson_samples=hutchinson_samples,
            )
        else:
            sampled_patch = self.flow_head.sample(
                z=decoder_out,
                cfg=cfg_scale,
            )  # (B * N_patches, dim_patch)
            if use_cfg:
                sampled_patch = sampled_patch[: sampled_patch.shape[0] // 2]
        sampled_patch = sampled_patch.view(-1, query_idx.shape[1], self.dim_patch)  # (B, N_patches, dim_patch)
        sampled_patch_latent = self.to_latent(sampled_patch)  # (B, N_patches, dim_latent)
        if return_attn:
            if return_log_prob:
                log_prob = log_prob.view(-1, query_idx.shape[1])
                return sampled_patch, sampled_patch_latent, log_prob, attn_intermediates
            return sampled_patch, sampled_patch_latent, attn_intermediates
        if return_log_prob:
            log_prob = log_prob.view(-1, query_idx.shape[1])
            return sampled_patch, sampled_patch_latent, log_prob
        return sampled_patch, sampled_patch_latent


class ArbitraryOrderGeneratorDiscrete(ArbitraryOrderGenerator):
    """
    An arbitrary order decoder which generates discrete VAE tokens.
    """
    def __init__(
        self,
        decoder: ArbitraryOrderDecoder,
        N_patches,
        patch_size,
        n_classes,
        n_discrete_tokens,
        dim_latent,
        dim_patch,
        positional_embedding: str = "learned",
        num_diffusion_steps: int = 10,
        diffusion_depth: int = 4,
        diffusion_width: int = 128,
        diffusion_batch_mul: int = 4,
        logit_sampling: Optional[dict] = None,
        logit_sampling_enabled: bool = False,
        logit_sampling_mean: float = 0.0,
        logit_sampling_std: float = 1.0,
        uncertainty_head: Optional[dict] = None,
        predict_uncertainty: bool = False,
        uncertainty_logvar_min: float = -7.0,
        uncertainty_logvar_max: float = 7.0,
        output_space: str = "v",
        use_class_conditioning: bool = True,
        use_random_start_token: bool = False,
        label_drop_prob: float = 0.0,
        n_memory_buffer_tokens: int = 0,
    ):
        super().__init__(
            decoder=decoder,
            N_patches=N_patches,
            patch_size=patch_size,
            n_classes=n_classes,
            dim_latent=dim_latent,
            dim_patch=dim_patch,
            positional_embedding=positional_embedding,
            num_diffusion_steps=num_diffusion_steps,
            diffusion_depth=diffusion_depth,
            diffusion_width=diffusion_width,
            diffusion_batch_mul=diffusion_batch_mul,
            logit_sampling=logit_sampling,
            logit_sampling_enabled=logit_sampling_enabled,
            logit_sampling_mean=logit_sampling_mean,
            logit_sampling_std=logit_sampling_std,
            uncertainty_head=uncertainty_head,
            predict_uncertainty=predict_uncertainty,
            uncertainty_logvar_min=uncertainty_logvar_min,
            uncertainty_logvar_max=uncertainty_logvar_max,
            output_space=output_space,
            use_class_conditioning=use_class_conditioning,
            use_random_start_token=use_random_start_token,
            label_drop_prob=label_drop_prob,
            n_memory_buffer_tokens=n_memory_buffer_tokens,
        )
        self.n_discrete_tokens = n_discrete_tokens
        self.to_logits = nn.Linear(dim_latent, n_discrete_tokens)

    def train_step(
        self,
        history,
        history_idx,
        query_idx,
        condition,
        target,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        return_per_sample: bool = False,
        return_per_step: bool = False,
        loss_mask: Optional[Tensor] = None,
    ):
        """
        Compute the Cross entropy loss for the given inputs.
        Args:
            history: (B, L, dim_latent) current history of generated patches
            history_idx:   (B, L) position idxes of known patches
            query_idx:     (B, L) position idxes of patches to generate
            condition: optional class labels (ignored if classifier-free)
        Returns:
            loss: Cross Entropy loss
        """
        decoder_out = self.forward(
            history,
            history_idx,
            query_idx,
            condition,
            history_mask=history_mask,
            history_is_latent=history_is_latent,
            causal=True
        )  # (B, N_patches, dim_latent)
        # put sequence in batch dimension for diffusion loss
        target = target.reshape(-1, self.dim_patch)  # (B * N_patches, dim_patch)
        decoder_out = decoder_out.reshape(-1, self.dim_latent)  # (B * N_patches, dim_latent)
        # compute cross entropy loss
        logits = self.to_logits(decoder_out)  # (B * N_patches, n_discrete_tokens)
        reduction = "none" if (return_per_sample or return_per_step or loss_mask is not None) else "mean"
        loss = nn.functional.cross_entropy(logits, target.long(), reduction=reduction)
        if not (return_per_sample or return_per_step or loss_mask is not None):
            return loss
        batch_size = history.shape[0]
        if query_idx.dim() > 1:
            query_len = query_idx.shape[1]
        else:
            query_len = 1
        loss = loss.view(batch_size, query_len)
        if loss_mask is not None:
            mask = loss_mask.to(device=loss.device)
            if mask.dtype != loss.dtype:
                mask = mask.to(dtype=loss.dtype)
            loss = loss * mask
        if return_per_step:
            return loss
        if loss_mask is None:
            return loss.mean(dim=1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return loss.sum(dim=1) / denom
    
    def generate(
        self,
        history,
        history_idx,
        query_idx,
        condition,
        history_mask: Optional[Tensor] = None,
        history_is_latent: Optional[bool] = None,
        cache: DecoderKVCache | GeneratorKVCache | None = None,
        return_attn: bool = False,
        return_log_prob: bool = False,
        log_prob_target: Optional[Tensor] = None,
        log_prob_use_jacfwd: bool = True,
    ):
        if return_log_prob or log_prob_target is not None:
            raise NotImplementedError("Log-probabilities are not supported for discrete generators.")
        decoder_forward = self.forward(
            history,
            history_idx,
            query_idx,
            condition,
            history_mask=history_mask,
            history_is_latent=history_is_latent,
            causal=False,
            cache=cache,
            return_attn=return_attn,
        )  # (B, N_patches, dim_latent)
        if return_attn:
            decoder_out, attn_intermediates = decoder_forward
        else:
            decoder_out = decoder_forward
            attn_intermediates = None
        logits = self.to_logits(decoder_out)  # (B, N_patches, n_discrete_tokens)
        probs = nn.functional.softmax(logits, dim=-1)  # (B, N_patches, n_discrete_tokens)
        sampled_tokens = torch.multinomial(probs.view(-1, self.n_discrete_tokens), num_samples=1)  # (B * N_patches, 1)
        sampled_tokens = sampled_tokens.view(-1, query_idx.shape[1])  # (B, N_patches)
        if return_attn:
            return sampled_tokens, decoder_out, attn_intermediates
        return sampled_tokens, decoder_out
