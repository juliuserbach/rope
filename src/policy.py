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
from typing import List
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

    def _normalize_condition(
        self,
        condition,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor | None:
        if not self.use_class_conditioning:
            return None
        if condition is None:
            raise ValueError("PointerPlanner requires class labels when class conditioning is enabled.")
        if not torch.is_tensor(condition):
            condition = torch.as_tensor(condition, device=device)
        else:
            condition = condition.to(device=device)
        if condition.ndim > 1:
            condition = condition.view(condition.shape[0], -1)
            if condition.shape[1] > 1:
                condition = condition.argmax(dim=1)
            else:
                condition = condition[:, 0]
        condition = condition.view(-1)
        if condition.numel() not in {1, batch_size}:
            raise ValueError(
                f"Condition tensor must have 1 or {batch_size} elements, received {condition.numel()}."
            )
        if condition.numel() == 1 and batch_size > 1:
            condition = condition.expand(batch_size)
        return condition.long()

    def forward(self, history, history_idx, mask, condition, *, use_sparse_queries: bool = False):
        """
        history: (B, L, dim_patch) observed patches in generation order
        history_idx: (B, L) long indices of observed patches (use -1 for padding)
        mask: (B, N_patches) bool, True = unobserved
        condition: optional class labels 
        returns: dist (masked categorical), value (B,)
        """
        B, L, _ = history.shape
        device = history.device
        N = mask.shape[1]

        pointer_d = self.mask_token.size(-1)
        condition = self._normalize_condition(condition, batch_size=B, device=device)

        if L > 0:
            history_proj = self.in_proj(history)  # (B, L, pointer_d)
            history_pos = self._positional_lookup(history_idx.clamp(min=0))
            history_valid = (history_idx >= 0).unsqueeze(-1)
            history_context = (history_proj + history_pos) * history_valid
        else:
            history_context = history.new_zeros(B, 0, pointer_d)
        if condition is not None:
            class_emb = self.class_token(condition).unsqueeze(1)  # (B, 1, pointer_d)
            history_context = torch.cat([class_emb, history_context], dim=1)  # (B, L+1, pointer_d)

        position_ids = torch.arange(N, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        candidate_mask = mask.to(torch.bool)

        if use_sparse_queries:
            avail_counts = candidate_mask.sum(dim=1)
            max_len = int(avail_counts.max().item())
            if max_len == 0:
                raise RuntimeError("PointerPlanner received a state with no available candidates.")

            base_token = self.mask_token[0, 0].unsqueeze(0)  # (1, pointer_d)
            candidate_queries = torch.zeros(B, max_len, pointer_d, device=device, dtype=history_context.dtype)
            full_feats = torch.zeros(B, N, pointer_d, device=device, dtype=history_context.dtype)
            positions_list: List[torch.Tensor] = []

            for b in range(B):
                pos_b = position_ids[b][candidate_mask[b]]
                positions_list.append(pos_b)
                len_b = pos_b.numel()
                if len_b == 0:
                    continue
                pos_embed = self._positional_lookup(pos_b)
                candidate_queries[b, :len_b] = base_token.expand(len_b, -1) + pos_embed

            cand_feats, _ = self.encoder(candidate_queries, history_context)

            for b, pos_b in enumerate(positions_list):
                len_b = pos_b.numel()
                if len_b == 0:
                    continue
                full_feats[b, pos_b] = cand_feats[b, :len_b]

            cand_feats = full_feats
        else:
            query_pos = self._positional_lookup(position_ids)
            candidate_queries = self.mask_token.expand(B, N, -1) + query_pos
            cand_feats, _ = self.encoder(candidate_queries, history_context)

        dist, value = self.pointer_policy(cand_feats, mask)
        return dist, value
            
    
