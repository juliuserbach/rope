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
        # projection to N_patches

        self.logit_head = nn.Linear(d, N_patches)   # per-candidate score
        self.value_head = nn.Linear(d, 1)   # state-value 

    def forward(self, cand_feats, mask):
        """
        cand_feats: (B, n_next_patches, d) features for all candidate positions
        mask:       (B, N_patches) bool, True = unobserved / valid candidate
        returns:    (dist, value)
        """
        mask_bool = mask.to(torch.bool)
        if not torch.all(mask_bool.any(dim=1)):
            raise RuntimeError("PointerPolicy received a state with no available actions.")

        logits = self.logit_head(cand_feats).squeeze(-1)  # (B, n_next_patches, N_patches)
        logits = logits.masked_fill(~mask_bool.unsqueeze(1), float("-inf"))
        assert logits.shape[1] == 1, "PointerPolicy currently only supports single-query inputs."
        logits = logits.squeeze(1)  # (B, N_patches)
        dist = Categorical(logits=logits)
        # compute state-value
        value = self.value_head(cand_feats.mean(dim=1)).squeeze(-1)  # (B,)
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
        n_queries: int,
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
            n_queries: (B, ) int/long tensors with number of candidate patches per batch item (should be the same over batch for now)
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

        # build queries
        queries = self.mask_token.repeat(B, n_queries, 1)  # (B, N_queries, pointer_d)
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
