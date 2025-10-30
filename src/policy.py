"""
Defines the models used for image generation.
Supports:
    - Causal Transformers
    - Bidirectional Transformers
    - DiT (Diffusion Transformer)
"""
import torch
import math
from torch import nn
from collections import OrderedDict
import einops
from einops.layers.torch import Rearrange
from torch.distributions.categorical import Categorical
from typing import Any, List, Optional, Tuple
from src.decoder_generator import ArbitraryOrderDecoder



class PointerPolicy(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        # Features per candidate patch j will be concatenated later:
        # [coord_emb_j, global_ctx, per-candidate signals (uncertainty, edges, etc.)]
        self.state_encoder = nn.Sequential(
            nn.Linear(d, d), nn.ReLU(),
            nn.Linear(d, d), nn.ReLU()
        )
        self.logit_head = nn.Linear(d, 1)   # per-candidate score
        self.value_head = nn.Linear(d, 1)   # state-value for baseline

    def forward(self, cand_feats, mask):
        """
        cand_feats: (B, N_patches, d) features for all candidate positions
        mask:       (B, N_patches) bool, True = unobserved / valid candidate
        returns:    (dist, value)
        """
        mask_bool = mask.to(torch.bool)
        if not torch.all(mask_bool.any(dim=1)):
            raise RuntimeError("PointerPolicy received a state with no available actions.")

        h = self.state_encoder(cand_feats)  # (B, N_patches, d)
        logits = self.logit_head(h).squeeze(-1)  # (B, N_patches)
        logits = logits.masked_fill(~mask_bool, float("-inf"))
        dist = Categorical(logits=logits)

        masked_h = torch.where(mask_bool.unsqueeze(-1), h, torch.zeros_like(h))
        denom = mask_bool.sum(dim=1, keepdim=True).clamp(min=1).to(masked_h.dtype)
        pooled = masked_h.sum(dim=1) / denom  # (B, d)
        value = self.value_head(pooled).squeeze(-1)  # (B,)
        return dist, value
    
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
            pointer_flash=False,
            positional_embedding='learned',
            use_class_conditioning: bool = True,
        ):
        super().__init__()
        self.in_proj = nn.Linear(dim_patch, pointer_d)  # +1 for mask channel
        self.encoder = ArbitraryOrderDecoder(
            dim_latent=pointer_d,
            depth=pointer_depth,
            heads=pointer_n_heads,
            ff_mult=pointer_ff_mult,
            dropout=pointer_dropout,
            flash=pointer_flash
        )
        self.pointer_policy = PointerPolicy(d=pointer_d)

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
            value: (B,) state-value estimates.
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
            history_proj = self.in_proj(history)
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
        candidate_counts = candidate_mask.sum(dim=1, dtype=torch.long)
        max_candidates = int(candidate_counts.max().item())
        if max_candidates == 0:
            raise RuntimeError("PointerPlanner received a batch with no valid candidate patches.")

        candidate_indices = torch.full(
            (B, max_candidates),
            fill_value=-1,
            dtype=torch.long,
            device=device,
        )

        batch_idx, row_idx = candidate_mask.nonzero(as_tuple=True)
        if batch_idx.numel() > 0:
            offset_chunks = [torch.arange(int(c.item()), device=device) for c in candidate_counts.tolist()]
            offsets = torch.cat(offset_chunks) if offset_chunks else torch.empty(0, device=device, dtype=torch.long)
            candidate_indices[batch_idx, offsets] = row_idx

        valid_candidate_mask = candidate_indices >= 0
        safe_candidate_indices = candidate_indices.clamp(min=0)

        candidate_pos = self._positional_lookup(safe_candidate_indices)
        mask_token = self.mask_token.expand(B, max_candidates, pointer_d)
        candidate_queries = mask_token + candidate_pos
        candidate_queries = torch.where(
            valid_candidate_mask.unsqueeze(-1),
            candidate_queries,
            torch.zeros_like(candidate_queries),
        )

        encoded, _ = self.encoder(
            x=candidate_queries,
            context=history_context,
            mask=valid_candidate_mask,
            context_mask=context_mask,
        )

        encoded_full = torch.zeros(
            B,
            candidate_mask.shape[1],
            pointer_d,
            device=device,
            dtype=encoded.dtype,
        )
        for b in range(B):
            valid_count = int(candidate_counts[b].item())
            if valid_count == 0:
                continue
            indices = candidate_indices[b, :valid_count]
            encoded_full[b, indices] = encoded[b, :valid_count]

        dist, value = self.pointer_policy(encoded_full, candidate_mask)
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