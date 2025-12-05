"""
Defines the models used for image generation.
Supports:
    - Causal Transformers
    - Bidirectional Transformers
    - DiT (Diffusion Transformer)
"""
from dataclasses import dataclass

import torch
import math
from torch import nn
from collections import OrderedDict
import einops
from einops.layers.torch import Rearrange
from torch.distributions.categorical import Categorical
from typing import Any, List, Optional, Tuple, Union
from x_transformers.attend import Intermediates
from src.decoder_generator import ArbitraryOrderDecoder, DecoderKVCache



class PointerPolicy(nn.Module):
    def __init__(self, d=256, N_patches=None):
        super().__init__()
        # Features per candidate patch j will be concatenated later:
        # [coord_emb_j, global_ctx, per-candidate signals (uncertainty, edges, etc.)]
        # projection to scalar per candidate

        self.logit_head = nn.Linear(d, 1)   # per-candidate score
        self.value_head = nn.Linear(d, 1)   # state-value 

    def forward(self, cand_feats, candidate_indices, mask):
        """
        cand_feats:         (B, n_queries, d) features for candidate positions (padded)
        candidate_indices:  (B, n_queries) long, indices of candidates, padded with -1
        mask:               (B, N_patches) bool, True = unobserved / valid candidate
        returns:    (dist, value)
        """
        mask_bool = mask.to(torch.bool)  # (B, N_patches)
        if not torch.all(mask_bool.any(dim=1)):
            raise RuntimeError("PointerPolicy received a state with no available actions.")

        query_mask = candidate_indices >= 0  # (B, n_queries)
        if not torch.all((query_mask.sum(dim=1) == mask_bool.sum(dim=1))):
            raise RuntimeError("Mismatch between candidate indices and mask in PointerPolicy.")

        # score each query independently, then scatter back to full patch logits
        per_query_logits = self.logit_head(cand_feats).squeeze(-1)  # (B, n_queries)
        mask_fill = torch.finfo(cand_feats.dtype).min
        per_query_logits = per_query_logits.masked_fill(~query_mask, mask_fill)

        B, N_patches = mask_bool.shape
        full_logits = torch.full(
            (B, N_patches), mask_fill, device=cand_feats.device, dtype=cand_feats.dtype
        )
        # write only valid query positions to avoid padded queries clobbering real indices
        batch_idx = torch.arange(B, device=cand_feats.device).unsqueeze(1).expand_as(candidate_indices)
        valid_positions = query_mask
        full_logits[batch_idx[valid_positions], candidate_indices[valid_positions]] = per_query_logits[valid_positions]
        full_logits = full_logits.masked_fill(~mask_bool, mask_fill)

        if not torch.all(torch.isfinite(full_logits).any(dim=1)):
            raise RuntimeError("PointerPolicy constructed invalid logits (no finite values per batch).")

        dist = Categorical(logits=full_logits)
        # compute state-value from valid query embeddings only
        valid_feats = torch.where(query_mask.unsqueeze(-1), cand_feats, torch.zeros_like(cand_feats))
        denom = query_mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
        value = self.value_head(valid_feats.sum(dim=1) / denom).squeeze(-1)  # (B,)
        return dist, value


@dataclass
class PointerAttentionSnapshot:
    attn_layers: List[Intermediates]
    history_indices: torch.Tensor
    
class PointerPlanner(nn.Module):
    SUPPORTED_POSITIONAL_EMBEDDINGS = {"learned", "sinusoidal"}
    """ Planner that selects which patches to generate next.
    """
    def __init__(self, 
            N_patches,
            dim_patch,
            n_classes=10,
            pointer_d=256,
            pointer_depth=6,
            pointer_n_heads=8,
            pointer_ff_mult=4.0,
            pointer_dropout=0.1,
            pointer_flash=True,
            positional_embedding='learned',
            use_class_conditioning: bool = True,
        ):
        super().__init__()
        self.to_latent = nn.Linear(dim_patch, pointer_d)  # +1 for mask channel
        self.encoder = ArbitraryOrderDecoder(
            dim_latent=pointer_d,
            depth=pointer_depth,
            heads=pointer_n_heads,
            ff_mult=pointer_ff_mult,
            dropout=pointer_dropout,
            flash=pointer_flash
        )
        self.pointer_policy = PointerPolicy(d=pointer_d, N_patches=N_patches)

        # learned candidate queries (fixed for all images) (mask + positional embeddings)
        self.mask_token = nn.Parameter(
            torch.randn(1, 1, pointer_d) * (pointer_d ** -0.5)
        )
        self.use_class_conditioning = bool(use_class_conditioning)
        if self.use_class_conditioning:
            # class token
            self.class_token = nn.Embedding(n_classes, pointer_d)
        else:
            self.register_parameter("class_token", None)

        pos_embed_type = positional_embedding.lower()
        if pos_embed_type not in self.SUPPORTED_POSITIONAL_EMBEDDINGS:
            raise ValueError(
                f"Unsupported positional embedding '{positional_embedding}'. "
                f"Choose from {sorted(self.SUPPORTED_POSITIONAL_EMBEDDINGS)}."
        )
        self.positional_embedding = pos_embed_type
        if self.positional_embedding == "learned":
            self.position_embeddings = nn.Embedding(N_patches, pointer_d)
            self.register_buffer("sinusoidal_positions", None, persistent=False)
        else:
            sinusoidal = self._build_sinusoidal_embeddings(N_patches, pointer_d)
            self.register_buffer("sinusoidal_positions", sinusoidal, persistent=False)
            self.position_embeddings = None
    
    def init_kv_cache(self) -> DecoderKVCache:
        """Return an empty decoder KV cache compatible with this generator."""
        return self.encoder.init_cache()

    @staticmethod
    def _build_sinusoidal_embeddings(num_positions: int, dim: int) -> torch.Tensor:
        position = torch.arange(num_positions, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
        embeddings = torch.zeros(num_positions, dim, dtype=torch.float32)
        embeddings[:, 0::2] = torch.sin(position * div_term)
        embeddings[:, 1::2] = torch.cos(position * div_term)
        return embeddings

    def _positional_lookup(self, indices: torch.Tensor) -> torch.Tensor:
        if self.positional_embedding == "learned":
            return self.position_embeddings(indices)
        assert self.sinusoidal_positions is not None
        return self.sinusoidal_positions[indices]

    
    def forward(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        candidate_mask: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
        cache: DecoderKVCache | None = None,
        return_attn: bool = False,
        **_: Any,
    ) -> Tuple[Categorical, torch.Tensor] | Tuple[Categorical, torch.Tensor, PointerAttentionSnapshot]:
        """
        Args:
            history: (B, L, dim_patch) padded history patches.
                     or  (B, L, dim_latent).
            history_idx: (B, L) padded indices for history entries (unused positions set to -1).
            candidate_mask: (B, N) bool tensor, True where the patch is still available.
            condition: optional class labels.
        history_mask: optional (B, L) bool mask indicating valid history slots.
        cache: optional kv-cache for the decoder.
        return_attn: when True, also returns the decoder attention intermediates.
        Returns:
            dist: masked categorical distribution over patches.
            value: (B,) state-value estimates.
            PointerAttentionSnapshot when `return_attn` is True.
        """

        device = history.device
        B = history.shape[0]
        pointer_d = self.mask_token.size(-1)

        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(torch.bool)

        if history.shape[1] == 0:
            history_context = history.new_zeros(B, 0, pointer_d)
            context_mask = history_mask
        else:
            history_proj = self.to_latent(history)
            safe_idx = history_idx.clamp(min=0)
            history_pos = self._positional_lookup(safe_idx)
            history_context = history_proj + history_pos
            history_context = torch.where(
                history_mask.unsqueeze(-1),
                history_context,
                torch.zeros_like(history_context),
            )
            context_mask = history_mask

        if condition is not None and self.use_class_conditioning:
            class_emb = self.class_token(condition).unsqueeze(1)
            history_context = torch.cat([class_emb, history_context], dim=1)
            class_mask = torch.ones(B, 1, dtype=torch.bool, device=device)
            context_mask = torch.cat([class_mask, context_mask], dim=1)

        # identify candidate indices and pad to batch max
        candidate_mask = candidate_mask.to(torch.bool)
        if not torch.all(candidate_mask.any(dim=1)):
            raise RuntimeError("PointerPlanner received a state with no available actions.")

        candidate_indices = candidate_mask.nonzero(as_tuple=False)
        n_candidates = candidate_mask.sum(dim=1)  # (B,)
        max_candidates = int(n_candidates.max().item())
        padded_indices = history_idx.new_full((B, max_candidates), -1)
        for b in range(B):
            count = int(n_candidates[b].item())
            if count > 0:
                padded_indices[b, :count] = candidate_indices[candidate_indices[:, 0] == b, 1]
        query_mask = padded_indices >= 0  # (B, max_candidates)

        # build queries
        safe_query_idx = padded_indices.clamp(min=0)
        query_pos = self._positional_lookup(safe_query_idx)
        queries = self.mask_token + query_pos  # broadcast add, (B, max_candidates, pointer_d)
        queries = torch.where(query_mask.unsqueeze(-1), queries, torch.zeros_like(queries))
        encoded, attn_layers = self.encoder(
            x=queries,
            context=history_context,
            context_mask=context_mask,
            cache=cache,
            return_attn=return_attn,
        )


        dist, value = self.pointer_policy(encoded, padded_indices, candidate_mask)
        
        if return_attn:
            snapshot = PointerAttentionSnapshot(
                attn_layers=attn_layers or [],
                history_indices=history_idx.detach().clone(),
            )
            return dist, value, snapshot
        return dist, value
            
    
class RandomPlanner(nn.Module):
    """ Planner that selects patches uniformly at random.
    """
    def __init__(self):
        super().__init__()

    def forward(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        candidate_mask: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
        **_: Any,
    ) -> Tuple[Categorical, torch.Tensor]:
        """
        Args:
            history: (B, L, dim_patch) padded history patches.
            history_idx: (B, L) padded indices for history entries (unused positions set to -1).
            candidate_mask: (B, N) bool tensor, True where the patch is still available.
            condition: optional class labels.
            history_mask: optional (B, L) bool mask indicating valid history slots.
        Returns:
            dist: masked categorical distribution over patches.
            value: (B,) state-value estimates (always zero).
        """
        device = history.device
        B = history.shape[0]

        candidate_mask = candidate_mask.to(torch.bool)
        dist = Categorical(logits=torch.where(
            candidate_mask,
            torch.zeros_like(candidate_mask, dtype=torch.float32),
            torch.full_like(candidate_mask, float("-inf"), dtype=torch.float32),
        ))
        value = torch.zeros(B, device=device, dtype=torch.float32)
        return dist, value


class LegacyPointerPolicy(nn.Module):
    """Pointer policy that assumes a single learned query (original behavior)."""

    def __init__(self, d=256, N_patches=None):
        super().__init__()
        self.logit_head = nn.Linear(d, N_patches)   # per-candidate score
        self.value_head = nn.Linear(d, 1)   # state-value

    def forward(self, cand_feats, mask):
        """
        cand_feats: (B, 1, d) features for the single candidate query
        mask:       (B, N_patches) bool, True = unobserved / valid candidate
        """
        mask_bool = mask.to(torch.bool)
        if not torch.all(mask_bool.any(dim=1)):
            raise RuntimeError("LegacyPointerPolicy received a state with no available actions.")

        logits = self.logit_head(cand_feats).squeeze(-1)  # (B, 1, N_patches)
        logits = logits.masked_fill(~mask_bool.unsqueeze(1), float("-inf"))
        if logits.shape[1] != 1:
            raise RuntimeError("LegacyPointerPolicy expects a single query.")
        logits = logits.squeeze(1)  # (B, N_patches)
        dist = Categorical(logits=logits)
        value = self.value_head(cand_feats.mean(dim=1)).squeeze(-1)  # (B,)
        return dist, value


class LegacyPointerPlanner(nn.Module):
    """
    Planner matching the original single-query behavior (no per-candidate queries).
    """
    SUPPORTED_POSITIONAL_EMBEDDINGS = PointerPlanner.SUPPORTED_POSITIONAL_EMBEDDINGS

    def __init__(
        self,
        N_patches,
        dim_patch,
        n_classes=10,
        pointer_d=256,
        pointer_depth=6,
        pointer_n_heads=8,
        pointer_ff_mult=4.0,
        pointer_dropout=0.1,
        pointer_flash=True,
        positional_embedding="learned",
        use_class_conditioning: bool = True,
    ):
        super().__init__()
        self.to_latent = nn.Linear(dim_patch, pointer_d)
        self.encoder = ArbitraryOrderDecoder(
            dim_latent=pointer_d,
            depth=pointer_depth,
            heads=pointer_n_heads,
            ff_mult=pointer_ff_mult,
            dropout=pointer_dropout,
            flash=pointer_flash,
        )
        self.pointer_policy = LegacyPointerPolicy(d=pointer_d, N_patches=N_patches)

        self.mask_token = nn.Parameter(
            torch.randn(1, 1, pointer_d) * (pointer_d ** -0.5)
        )
        self.use_class_conditioning = bool(use_class_conditioning)
        if self.use_class_conditioning:
            self.class_token = nn.Embedding(n_classes, pointer_d)
        else:
            self.register_parameter("class_token", None)

        pos_embed_type = positional_embedding.lower()
        if pos_embed_type not in self.SUPPORTED_POSITIONAL_EMBEDDINGS:
            raise ValueError(
                f"Unsupported positional embedding '{positional_embedding}'. "
                f"Choose from {sorted(self.SUPPORTED_POSITIONAL_EMBEDDINGS)}."
            )
        self.positional_embedding = pos_embed_type
        if self.positional_embedding == "learned":
            self.position_embeddings = nn.Embedding(N_patches, pointer_d)
            self.register_buffer("sinusoidal_positions", None, persistent=False)
        else:
            sinusoidal = PointerPlanner._build_sinusoidal_embeddings(N_patches, pointer_d)
            self.register_buffer("sinusoidal_positions", sinusoidal, persistent=False)
            self.position_embeddings = None

    def init_kv_cache(self) -> DecoderKVCache:
        return self.encoder.init_cache()

    def _positional_lookup(self, indices: torch.Tensor) -> torch.Tensor:
        if self.positional_embedding == "learned":
            return self.position_embeddings(indices)
        assert self.sinusoidal_positions is not None
        return self.sinusoidal_positions[indices]

    def forward(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        candidate_mask: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
        cache: DecoderKVCache | None = None,
        return_attn: bool = False,
        **_: Any,
    ):
        device = history.device
        B = history.shape[0]
        pointer_d = self.mask_token.size(-1)

        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(torch.bool)

        if history.shape[1] == 0:
            history_context = history.new_zeros(B, 0, pointer_d)
            context_mask = history_mask
        else:
            history_proj = self.to_latent(history)
            safe_idx = history_idx.clamp(min=0)
            history_pos = self._positional_lookup(safe_idx)
            history_context = history_proj + history_pos
            history_context = torch.where(
                history_mask.unsqueeze(-1),
                history_context,
                torch.zeros_like(history_context),
            )
            context_mask = history_mask

        if condition is not None and self.use_class_conditioning:
            class_emb = self.class_token(condition).unsqueeze(1)
            history_context = torch.cat([class_emb, history_context], dim=1)
            class_mask = torch.ones(B, 1, dtype=torch.bool, device=device)
            context_mask = torch.cat([class_mask, context_mask], dim=1)

        candidate_mask = candidate_mask.to(torch.bool)
        if not torch.all(candidate_mask.any(dim=1)):
            raise RuntimeError("LegacyPointerPlanner received a state with no available actions.")

        # single learned query (original behavior)
        queries = self.mask_token.repeat(B, 1, 1)
        encoded, attn_layers = self.encoder(
            x=queries,
            context=history_context,
            context_mask=context_mask,
            cache=cache,
            return_attn=return_attn,
        )

        dist, value = self.pointer_policy(encoded, candidate_mask)

        if return_attn:
            snapshot = PointerAttentionSnapshot(
                attn_layers=attn_layers or [],
                history_indices=history_idx.detach().clone(),
            )
            return dist, value, snapshot
        return dist, value
