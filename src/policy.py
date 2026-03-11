"""
Defines the models used for image generation.
Supports:
    - Causal Transformers
    - Bidirectional Transformers
    - DiT (Diffusion Transformer)
"""
from dataclasses import dataclass
from contextlib import nullcontext
from types import SimpleNamespace

import torch
import math
from torch import nn
import torch.nn.functional as F
from collections import OrderedDict
import einops
from einops.layers.torch import Rearrange
from torch.distributions.categorical import Categorical
from typing import Any, List, Optional, Tuple
from src.torch_transformer import Intermediates
from src.decoder_generator import ArbitraryOrderDecoder, DecoderKVCache


class SequentialMaskedKDistribution:
    """
    Multi-head categorical sampler with no-replacement masking across heads.
    """

    def __init__(self, logits: torch.Tensor, candidate_mask: torch.Tensor):
        if logits.ndim != 3:
            raise ValueError("Expected logits with shape (B, K, N).")
        if candidate_mask.ndim != 2:
            raise ValueError("Expected candidate_mask with shape (B, N).")
        if logits.shape[0] != candidate_mask.shape[0] or logits.shape[2] != candidate_mask.shape[1]:
            raise ValueError("logits and candidate_mask dimensions do not match.")
        self.logits = logits
        self.candidate_mask = candidate_mask.to(dtype=torch.bool, device=logits.device)
        if not torch.all(self.candidate_mask.any(dim=1)):
            raise RuntimeError("SequentialMaskedKDistribution requires at least one candidate per row.")

    @property
    def probs(self) -> torch.Tensor:
        mask_fill = torch.finfo(self.logits.dtype).min
        masked_logits = self.logits.masked_fill(~self.candidate_mask.unsqueeze(1), mask_fill)
        return torch.softmax(masked_logits, dim=-1)

    def _sample_impl(self, greedy: bool) -> torch.Tensor:
        batch_size, k_heads, _ = self.logits.shape
        avail = self.candidate_mask.clone()
        actions = torch.full((batch_size, k_heads), -1, device=self.logits.device, dtype=torch.long)
        mask_fill = torch.finfo(self.logits.dtype).min
        for head in range(k_heads):
            valid = avail.any(dim=1)
            if not bool(valid.any()):
                break
            masked_logits = self.logits[:, head, :].masked_fill(~avail, mask_fill)
            if greedy:
                selected = masked_logits.argmax(dim=-1)
            else:
                selected = Categorical(logits=masked_logits).sample()
            actions[valid, head] = selected[valid]
            selected_mask = torch.zeros_like(avail)
            selected_mask.scatter_(1, selected.unsqueeze(-1), True)
            selected_mask = selected_mask & valid.unsqueeze(-1)
            avail = avail & (~selected_mask)
        return actions

    def sample(self) -> torch.Tensor:
        return self._sample_impl(greedy=False)

    def greedy_sample(self) -> torch.Tensor:
        return self._sample_impl(greedy=True)

    def log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        if actions.ndim != 2:
            raise ValueError("Expected actions with shape (B, K).")
        batch_size, k_heads = actions.shape
        if batch_size != self.logits.shape[0] or k_heads != self.logits.shape[1]:
            raise ValueError("Action shape does not match distribution shape.")
        avail = self.candidate_mask.clone()
        joint_log_prob = torch.zeros(batch_size, device=self.logits.device, dtype=self.logits.dtype)
        mask_fill = torch.finfo(self.logits.dtype).min
        for head in range(k_heads):
            has_avail = avail.any(dim=1)
            action_h = actions[:, head]
            valid = has_avail & (action_h >= 0)
            if not bool(valid.any()):
                continue
            safe_action = action_h.clamp(min=0, max=self.logits.shape[2] - 1)
            masked_logits = self.logits[:, head, :].masked_fill(~avail, mask_fill)
            log_probs = torch.log_softmax(masked_logits, dim=-1)
            picked = log_probs.gather(1, safe_action.unsqueeze(-1)).squeeze(-1)
            joint_log_prob = joint_log_prob + torch.where(valid, picked, torch.zeros_like(picked))
            selected_mask = torch.zeros_like(avail)
            selected_mask.scatter_(1, safe_action.unsqueeze(-1), True)
            selected_mask = selected_mask & valid.unsqueeze(-1)
            avail = avail & (~selected_mask)
        return joint_log_prob

    def entropy(self) -> torch.Tensor:
        batch_size, k_heads, _ = self.logits.shape
        avail = self.candidate_mask.clone()
        entropy_sum = torch.zeros(batch_size, device=self.logits.device, dtype=self.logits.dtype)
        mask_fill = torch.finfo(self.logits.dtype).min
        for head in range(k_heads):
            valid = avail.any(dim=1)
            if not bool(valid.any()):
                break
            masked_logits = self.logits[:, head, :].masked_fill(~avail, mask_fill)
            log_probs = torch.log_softmax(masked_logits, dim=-1)
            probs = torch.exp(log_probs)
            ent = -(probs * log_probs).sum(dim=-1)
            entropy_sum = entropy_sum + torch.where(valid, ent, torch.zeros_like(ent))
            greedy_choice = masked_logits.argmax(dim=-1)
            selected_mask = torch.zeros_like(avail)
            selected_mask.scatter_(1, greedy_choice.unsqueeze(-1), True)
            selected_mask = selected_mask & valid.unsqueeze(-1)
            avail = avail & (~selected_mask)
        return entropy_sum


class PointerPolicy(nn.Module):
    def __init__(self, d=256, N_patches=None, use_value_head: bool = False):
        super().__init__()
        # Features per candidate patch j will be concatenated later:
        # [coord_emb_j, global_ctx, per-candidate signals (uncertainty, edges, etc.)]
        # projection to scalar per candidate

        self.logit_head = nn.Linear(d, 1)   # per-candidate score
        self.value_head = nn.Linear(d, 1) if use_value_head else None

    def forward(self, cand_feats, candidate_indices, mask):
        """
        cand_feats:         (B, n_queries, d) features for candidate positions (padded)
        candidate_indices:  (B, n_queries) long, indices of candidates, padded with -1
        mask:               (B, N_patches) bool, True = unobserved / valid candidate
        returns:    (dist, value) where value is zero when no value head is configured.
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
        if self.value_head is not None:
            # compute state-value from valid query embeddings only
            valid_feats = torch.where(query_mask.unsqueeze(-1), cand_feats, torch.zeros_like(cand_feats))
            denom = query_mask.sum(dim=1).clamp(min=1).unsqueeze(-1)
            value = self.value_head(valid_feats.sum(dim=1) / denom).squeeze(-1)  # (B,)
        else:
            value = cand_feats.new_zeros(B)
        return dist, value


class GeneratorLogProbPlanner(nn.Module):
    """
    Non-learned baseline planner:
    score all available patch indices by generator log-probability at the current
    state and pick the highest-scoring action.
    """

    def __init__(
        self,
        generator: nn.Module,
        N_patches: int,
        dim_patch: int,
        pointer_d: int | None = None,
        pointer_depth: int | None = None,
        pointer_n_heads: int | None = None,
        pointer_ff_mult: float | None = None,
        pointer_dropout: float | None = None,
        pointer_flash: bool | None = None,
        positional_embedding: str | None = None,
        output_head: str | None = None,
        n_classes: int = 10,
        use_class_conditioning: bool = False,
        *,
        log_prob_use_jacfwd: bool = True,
        divergence_method: str = "exact",
        hutchinson_noise_type: str = "rademacher",
        hutchinson_samples: int = 1,
        log_prob_compile: bool = False,
        log_prob_precision: str = "match",
        score_num_samples: int = 1,
        deterministic: bool = True,
    ) -> None:
        super().__init__()
        del (
            dim_patch,
            pointer_d,
            pointer_depth,
            pointer_n_heads,
            pointer_ff_mult,
            pointer_dropout,
            pointer_flash,
            positional_embedding,
            output_head,
            n_classes,
            use_class_conditioning,
        )
        if score_num_samples < 1:
            raise ValueError("score_num_samples must be >= 1.")
        self.generator = generator
        self.num_patches = int(N_patches)
        self.log_prob_use_jacfwd = bool(log_prob_use_jacfwd)
        self.divergence_method = str(divergence_method)
        self.hutchinson_noise_type = str(hutchinson_noise_type)
        self.hutchinson_samples = int(hutchinson_samples)
        self.log_prob_compile = bool(log_prob_compile)
        normalized_precision = str(log_prob_precision).lower()
        if normalized_precision in {"float32", "32"}:
            normalized_precision = "fp32"
        elif normalized_precision in {"auto", "same", "bf16", "bfloat16"}:
            normalized_precision = "match"
        if normalized_precision not in {"fp32", "match"}:
            raise ValueError("log_prob_precision must be 'fp32' or 'match'.")
        self.log_prob_precision = normalized_precision
        self.score_num_samples = int(score_num_samples)
        self.deterministic = bool(deterministic)
        # Keeps optimiser construction compatible with policy-training code paths.
        self.logit_bias = nn.Parameter(torch.zeros(1))

    def _score_actions(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        candidate_mask: torch.Tensor,
        condition: Optional[torch.Tensor],
        history_mask: Optional[torch.Tensor],
        cache: Optional[Any],
    ) -> torch.Tensor:
        batch_size, num_patches = candidate_mask.shape
        if num_patches != self.num_patches:
            raise ValueError(
                f"Candidate mask width {num_patches} does not match planner "
                f"num_patches {self.num_patches}."
            )
        n_candidates = candidate_mask.sum(dim=1)
        max_candidates = int(n_candidates.max().item())
        if max_candidates <= 0:
            raise RuntimeError("No candidate actions available for log-prob scoring.")

        # Build a padded candidate index tensor (B, max_candidates), using -1
        # for padding so the generator can ignore non-candidate query slots.
        query_idx = torch.full(
            (batch_size, max_candidates),
            -1,
            device=history.device,
            dtype=torch.long,
        )
        flat_candidates = candidate_mask.nonzero(as_tuple=False)
        flat_positions = flat_candidates[:, 1]
        offset = 0
        counts = n_candidates.tolist()
        for b, count in enumerate(counts):
            c = int(count)
            if c > 0:
                query_idx[b, :c] = flat_positions[offset : offset + c]
                offset += c

        # Draw S independent noise samples per state and share each sample
        # across all candidate locations (common-random-numbers ranking).
        base_noise = torch.randn(
            self.score_num_samples,
            batch_size,
            1,
            self.generator.dim_patch,
            device=history.device,
            dtype=history.dtype,
        )
        log_prob_noise = base_noise.expand(
            self.score_num_samples,
            batch_size,
            max_candidates,
            self.generator.dim_patch,
        ).contiguous()
        with torch.no_grad():
            decoder_out = self.generator.forward(
                history,
                history_idx,
                query_idx,
                condition,
                history_mask=history_mask,
                causal=True,
                cache=cache,
            )
            if hasattr(self.generator, "flow_head"):
                sample_fn = (
                    self.generator.flow_head.sample_with_log_prob_compiled
                    if self.log_prob_compile
                    else self.generator.flow_head.sample_with_log_prob
                )
            elif hasattr(self.generator, "_head_adapter"):
                sample_fn = (
                    self.generator._head_adapter.sample_with_log_prob_compiled
                    if self.log_prob_compile
                    else self.generator._head_adapter.sample_with_log_prob
                )
            else:
                raise TypeError("Generator does not expose a supported log-prob sampling head.")

            flat_z = decoder_out.reshape(-1, decoder_out.shape[-1])
            # Exact divergence (jacfwd/jacrev) is significantly less robust under
            # reduced precision + autocast (notably around LayerNorm kernels).
            # Run this path in fp32 regardless of "match" to avoid runtime failures.
            force_fp32_logprob = (
                self.log_prob_precision == "fp32"
                or self.divergence_method == "exact"
            )
            disable_autocast = (
                torch.autocast(device_type="cuda", enabled=False)
                if force_fp32_logprob and history.device.type == "cuda"
                else nullcontext()
            )
            with disable_autocast:
                working_dtype = torch.float32 if force_fp32_logprob else flat_z.dtype
                flat_z_rep = flat_z.to(dtype=working_dtype).repeat(
                    self.score_num_samples, 1
                )
                noise_flat = log_prob_noise.reshape(-1, self.generator.dim_patch).to(
                    dtype=working_dtype
                )

                _, log_prob_flat = sample_fn(
                    z=flat_z_rep,
                    cfg=1.0,
                    use_jacfwd=self.log_prob_use_jacfwd,
                    divergence_method=self.divergence_method,
                    hutchinson_noise_type=self.hutchinson_noise_type,
                    hutchinson_samples=self.hutchinson_samples,
                    noise=noise_flat,
                )
            # Compiled flow heads may return CUDAGraph-managed output buffers
            # that are overwritten on the next invocation.
            score = (
                log_prob_flat.view(self.score_num_samples, batch_size, max_candidates)
                .mean(dim=0)
                .clone()
            )

        # Scatter candidate scores back to full patch axis.
        score_full = torch.full(
            (batch_size, self.num_patches),
            torch.finfo(score.dtype).min,
            device=score.device,
            dtype=score.dtype,
        )
        valid = query_idx >= 0
        if bool(valid.any()):
            batch_idx = torch.arange(batch_size, device=score.device).unsqueeze(1).expand_as(query_idx)
            score_full[batch_idx[valid], query_idx[valid]] = score[valid]
        return score_full

    def init_kv_cache(self):
        init_cache = getattr(self.generator, "init_kv_cache", None)
        if callable(init_cache):
            return init_cache()
        return None

    def forward(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        candidate_mask: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
        cache=None,
        **_: Any,
    ) -> tuple[Categorical, torch.Tensor]:
        candidate_mask = candidate_mask.to(device=history.device, dtype=torch.bool)
        if not torch.all(candidate_mask.any(dim=1)):
            raise RuntimeError(
                "GeneratorLogProbPlanner received a state with no available actions."
            )
        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(device=history.device, dtype=torch.bool)

        action_scores = self._score_actions(
            history=history,
            history_idx=history_idx,
            candidate_mask=candidate_mask,
            condition=condition,
            history_mask=history_mask,
            cache=cache,
        ).to(dtype=torch.float32)
        mask_fill = torch.finfo(action_scores.dtype).min
        action_scores = action_scores.masked_fill(~candidate_mask, mask_fill)

        if self.deterministic:
            actions = action_scores.argmax(dim=1)
            logits = torch.full_like(action_scores, mask_fill)
            logits = logits + self.logit_bias
            batch_idx = torch.arange(logits.shape[0], device=logits.device)
            logits[batch_idx, actions] = 0.0
        else:
            logits = action_scores + self.logit_bias

        dist = Categorical(logits=logits)
        value = torch.zeros(
            history.shape[0],
            device=history.device,
            dtype=torch.float32,
        )
        return dist, value


@dataclass
class PointerAttentionSnapshot:
    attn_layers: List[Any]
    history_indices: torch.Tensor
    query_positions: Optional[torch.Tensor] = None


@dataclass
class CausalSelfAttentionCache:
    key: Optional[torch.Tensor] = None
    value: Optional[torch.Tensor] = None


@dataclass
class CausalOrderPlannerCache:
    layer_states: List[CausalSelfAttentionCache]
    key_padding_mask: Optional[torch.Tensor] = None  # True for padded positions.
    cached_len: int = 0
    cached_valid_lens: Optional[torch.Tensor] = None
    last_hidden: Optional[torch.Tensor] = None

    def clone(self) -> "CausalOrderPlannerCache":
        return CausalOrderPlannerCache(
            layer_states=[
                CausalSelfAttentionCache(
                    key=state.key.clone() if state.key is not None else None,
                    value=state.value.clone() if state.value is not None else None,
                )
                for state in self.layer_states
            ],
            key_padding_mask=self.key_padding_mask.clone() if self.key_padding_mask is not None else None,
            cached_len=int(self.cached_len),
            cached_valid_lens=(
                self.cached_valid_lens.clone() if self.cached_valid_lens is not None else None
            ),
            last_hidden=self.last_hidden.clone() if self.last_hidden is not None else None,
        )
    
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
            flash=pointer_flash,
            causal=False,
        )
        self.pointer_policy = PointerPolicy(d=pointer_d, N_patches=N_patches, use_value_head=False)

        # learned candidate queries (fixed for all images) (mask + positional embeddings)
        self.mask_token = nn.Parameter(
            torch.randn(1, 1, pointer_d) * (pointer_d ** -0.5)
        )
        self.use_class_conditioning = bool(use_class_conditioning)
        self.n_prefix_tokens = 0
        self.n_condition_tokens = 1 if self.use_class_conditioning else 0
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
            condition: optional class labels (B,).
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

        cond_tokens, cond_mask = _encode_condition_tokens(
            condition,
            batch_size=B,
            use_class_conditioning=self.use_class_conditioning,
            class_token=self.class_token,
            device=device,
            dtype=history_context.dtype,
        )
        if cond_tokens is not None and cond_mask is not None:
            history_context = torch.cat([cond_tokens, history_context], dim=1)
            context_mask = torch.cat([cond_mask, context_mask], dim=1)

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

class _CausalSelfAttentionBlock(nn.Module):
    """Lightweight causal self-attention block used by CausalOrderPlanner."""

    def __init__(
        self,
        dim: int,
        heads: int,
        ff_hidden: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_attn = nn.LayerNorm(dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, ff_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_hidden, dim),
            nn.Dropout(dropout),
        )

    def _project_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        qkv = F.linear(x, self.attn.in_proj_weight, self.attn.in_proj_bias)
        return qkv.chunk(3, dim=-1)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = self.attn.num_heads
        head_dim = D // H
        return x.view(B, L, H, head_dim).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        B, H, L, D = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, H * D)

    def _combine_masks(
        self,
        *,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        q_len: int,
        k_len: int,
        batch_size: int,
    ) -> Optional[torch.Tensor]:
        # Returns a boolean mask in `nn.MultiheadAttention` convention:
        # True = blocked (NOT allowed to attend). SDPA uses the opposite (True = allowed).
        merged_mask = None
        if key_padding_mask is not None:
            if key_padding_mask.shape[-1] != k_len:
                raise ValueError("key_padding_mask length does not match key length.")
            pad_mask = key_padding_mask.view(batch_size, 1, 1, k_len).expand(
                batch_size, 1, q_len, k_len
            )
            merged_mask = pad_mask
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
            elif attn_mask.dim() == 3:
                attn_mask = attn_mask.unsqueeze(1)
            if attn_mask.shape[-2:] != (q_len, k_len):
                raise ValueError("attn_mask shape does not match query/key lengths.")
            if merged_mask is None:
                merged_mask = attn_mask
            else:
                merged_mask = merged_mask | attn_mask
        return merged_mask

    def forward(
        self,
        x: torch.Tensor,
        *,
        attn_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
        return_attn: bool = False,
        cache: Optional[CausalSelfAttentionCache] = None,
    ) -> Tuple[torch.Tensor, Optional[Any]]:
        norm_x = self.norm_attn(x)
        if cache is None:
            attn_out, attn_weights = self.attn(
                norm_x,
                norm_x,
                norm_x,
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                need_weights=return_attn,
                average_attn_weights=False,
            )
        else:
            q, k, v = self._project_qkv(norm_x)
            q = self._split_heads(q)
            k = self._split_heads(k)
            v = self._split_heads(v)
            if cache.key is not None and cache.value is not None:
                k = torch.cat([cache.key, k], dim=2)
                v = torch.cat([cache.value, v], dim=2)
            cache.key = k
            cache.value = v

            q_len = q.size(2)
            k_len = k.size(2)
            merged_mask = self._combine_masks(
                attn_mask=attn_mask,
                key_padding_mask=key_padding_mask,
                q_len=q_len,
                k_len=k_len,
                batch_size=q.size(0),
            )
            # SDPA boolean masks use True=allowed, so invert the MultiheadAttention-style mask.
            # Example: MHA [[F,T]] (block k1) -> SDPA [[T,F]] (allow only k0).
            sdpa_mask = (~merged_mask) if merged_mask is not None else None
            dropout_p = float(self.attn.dropout) if self.training else 0.0
            attn_out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=sdpa_mask, dropout_p=dropout_p, is_causal=False
            )
            attn_out = self._merge_heads(attn_out)
            attn_out = self.attn.out_proj(attn_out)
            attn_weights = None
        x = x + attn_out
        x = x + self.ff(self.norm_ff(x))

        attn_record: Optional[Intermediates]
        if return_attn:
            attn_record = SimpleNamespace(post_softmax_attn=attn_weights)
        else:
            attn_record = None
        return x, attn_record


class CausalOrderPlanner(nn.Module):
    """Autoregressive planner that predicts the next patch location in one shot."""

    SUPPORTED_POSITIONAL_EMBEDDINGS = {"learned", "sinusoidal"}

    def __init__(
        self,
        N_patches: int,
        dim_patch: int,
        n_classes: int = 10,
        pointer_d: int = 256,
        pointer_depth: int = 4,
        pointer_n_heads: int = 8,
        pointer_ff_mult: float = 4.0,
        pointer_dropout: float = 0.1,
        pointer_flash: bool = False,  # unused; kept for config compatibility
        positional_embedding: str = "sinusoidal",
        output_head: str = "dot",
        use_class_conditioning: bool = True,
        thinking_steps: int = 8,
        thinking_mode: str = "none",
    ) -> None:
        super().__init__()
        self.dim_model = int(pointer_d)
        self.num_patches = int(N_patches)
        self.use_class_conditioning = bool(use_class_conditioning)
        self.n_prefix_tokens = 1  # start token
        self.n_condition_tokens = 1 if self.use_class_conditioning else 0

        self.to_latent = nn.Linear(dim_patch, self.dim_model)
        self.start_token = nn.Parameter(
            torch.randn(1, 1, self.dim_model) * (self.dim_model ** -0.5)
        )
        if self.use_class_conditioning:
            self.class_token = nn.Embedding(n_classes, self.dim_model)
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
            self.position_map = nn.Parameter(torch.randn(self.num_patches, self.dim_model))
        else:
            sinusoidal = PointerPlanner._build_sinusoidal_embeddings(self.num_patches, self.dim_model)
            self.register_buffer("position_map", sinusoidal, persistent=False)

        head_type = str(output_head).lower()
        if head_type not in {"dot", "linear"}:
            raise ValueError("output_head must be 'dot' or 'linear'.")
        self.output_head = head_type
        if self.output_head == "linear":
            self.head_norm = nn.RMSNorm(self.dim_model)
            self.head = nn.Linear(self.dim_model, self.num_patches)
        else:
            self.register_module("head_norm", None)
            self.register_module("head", None)

        ff_hidden = int(self.dim_model * pointer_ff_mult)
        self.layers = nn.ModuleList(
            [
                _CausalSelfAttentionBlock(
                    dim=self.dim_model,
                    heads=pointer_n_heads,
                    ff_hidden=ff_hidden,
                    dropout=pointer_dropout,
                )
                for _ in range(pointer_depth)
            ]
        )

        self.thinking_steps = int(thinking_steps)
        if self.thinking_steps < 0:
            raise ValueError("thinking_steps must be >= 0.")
        mode = str(thinking_mode).strip().lower()
        if mode in {"off", "false", "0"}:
            mode = "none"
        if mode not in {"none", "last_only"}:
            raise ValueError("thinking_mode must be 'none' or 'last_only'.")
        self.thinking_mode = mode

    def init_kv_cache(self) -> None:
        return CausalOrderPlannerCache(
            layer_states=[CausalSelfAttentionCache() for _ in self.layers],
            cached_len=0,
        )

    def _positional_lookup(self, indices: torch.Tensor) -> torch.Tensor:
        if self.positional_embedding == "learned":
            return self.position_map[indices]
        assert self.position_map is not None
        return self.position_map[indices]

    def _build_causal_mask(self, seq_len: int, device: torch.device) -> torch.Tensor:
        if seq_len <= 0:
            raise ValueError("Sequence length must be positive for causal masking.")
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def _apply_head(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.output_head == "linear":
            assert self.head_norm is not None
            assert self.head is not None
            normed = self.head_norm(hidden)
            return self.head(normed)
        if self.positional_embedding == "learned":
            pos_all = self.position_map
        else:
            pos_all = self.position_map.to(device=hidden.device, dtype=hidden.dtype)
        scale = math.sqrt(self.dim_model)
        return torch.matmul(hidden, pos_all.t()) / scale

    def _effective_candidate_mask(
        self,
        candidate_mask: torch.Tensor,
        history_idx: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.thinking_mode != "last_only" or self.thinking_steps <= 0:
            return candidate_mask
        if history_idx.numel() == 0:
            return candidate_mask
        if history_idx.shape != history_mask.shape:
            raise ValueError("history_idx and history_mask must have the same shape.")

        valid_history = history_mask.to(torch.bool)
        valid_patch = valid_history & (history_idx >= 0) & (history_idx < self.num_patches)
        if not bool(valid_patch.any()):
            return candidate_mask

        batch_size, seq_len = history_idx.shape
        device = history_idx.device
        batch_idx = torch.arange(batch_size, device=device)

        safe_idx = history_idx.clamp(min=0, max=self.num_patches - 1)
        visited = torch.zeros(
            batch_size, self.num_patches, device=device, dtype=torch.bool
        )
        visited.scatter_(1, safe_idx, valid_patch)

        generated_steps = valid_patch.sum(dim=1)
        unique_steps = visited.sum(dim=1)
        revisits_used = (generated_steps - unique_steps).clamp(min=0)
        budget_available = revisits_used < self.thinking_steps
        if not bool(budget_available.any()):
            return candidate_mask

        positions = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
        masked_positions = torch.where(
            valid_patch,
            positions,
            torch.full_like(positions, -1),
        )
        last_pos = masked_positions.max(dim=1).values
        has_last = last_pos >= 0

        enable_last = budget_available & has_last
        if not bool(enable_last.any()):
            return candidate_mask

        last_patch = history_idx[batch_idx, last_pos.clamp(min=0)]
        valid_last_patch = (last_patch >= 0) & (last_patch < self.num_patches)
        enable_last = enable_last & valid_last_patch
        if not bool(enable_last.any()):
            return candidate_mask

        effective_mask = candidate_mask.clone()
        effective_mask[batch_idx[enable_last], last_patch[enable_last]] = True
        return effective_mask

    @staticmethod
    def _last_valid_indices(token_mask: torch.Tensor) -> torch.Tensor:
        if token_mask.ndim != 2:
            raise ValueError("token_mask must have shape (B, L).")
        if token_mask.shape[1] == 0:
            return torch.zeros(token_mask.shape[0], device=token_mask.device, dtype=torch.long)
        pos = torch.arange(token_mask.shape[1], device=token_mask.device, dtype=torch.long).unsqueeze(0)
        pos = pos.expand(token_mask.shape[0], -1)
        masked_pos = torch.where(token_mask, pos, torch.full_like(pos, -1))
        last_idx = masked_pos.max(dim=1).values
        return last_idx.clamp_min(0)

    def forward(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        candidate_mask: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
        cache: Optional[CausalOrderPlannerCache] = None,
        return_attn: bool = False,
        return_sequence_logits: bool = False,
        **_: Any,
    ) -> (
        Tuple[Categorical | SequentialMaskedKDistribution, torch.Tensor]
        | Tuple[Categorical | SequentialMaskedKDistribution, torch.Tensor, PointerAttentionSnapshot]
        | torch.Tensor
    ):
        device = history.device
        B, L = history.shape[0], history.shape[1]

        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(torch.bool)

        if return_sequence_logits:
            if return_attn:
                raise ValueError(
                    "return_attn is not supported when return_sequence_logits=True."
                )
            return self.sequence_logits(
                history,
                history_idx,
                condition,
                history_mask=history_mask,
            )

        candidate_mask = candidate_mask.to(torch.bool)
        if not torch.all(candidate_mask.any(dim=1)):
            raise RuntimeError("CausalOrderPlanner received a state with no available actions.")

        if return_attn and cache is not None:
            cache.layer_states = [CausalSelfAttentionCache() for _ in self.layers]
            cache.key_padding_mask = None
            cache.cached_len = 0
            cache.cached_valid_lens = None
            cache.last_hidden = None
            cache = None

        if L == 0:
            history_tokens = history.new_zeros(B, 0, self.dim_model)
        else:
            history_proj = self.to_latent(history)
            safe_idx = history_idx.clamp(min=0)
            pos = self._positional_lookup(safe_idx).to(dtype=history_proj.dtype, device=history_proj.device)
            history_tokens = history_proj + pos
            history_tokens = torch.where(
                history_mask.unsqueeze(-1),
                history_tokens,
                torch.zeros_like(history_tokens),
            )

        start = self.start_token.to(device=device, dtype=history_tokens.dtype)
        start = start.expand(B, 1, -1)

        tokens = [start]
        token_mask = [torch.ones(B, 1, device=device, dtype=torch.bool)]
        cond_tokens, cond_mask = _encode_condition_tokens(
            condition,
            batch_size=B,
            use_class_conditioning=self.use_class_conditioning,
            class_token=self.class_token,
            device=device,
            dtype=history_tokens.dtype,
        )
        if cond_tokens is not None and cond_mask is not None:
            tokens.insert(0, cond_tokens)
            token_mask.insert(0, cond_mask)

        tokens.append(history_tokens)
        token_mask.append(history_mask)
        tokens_cat = torch.cat(tokens, dim=1)
        token_mask_cat = torch.cat(token_mask, dim=1)

        if cache is None:
            causal_mask = self._build_causal_mask(tokens_cat.size(1), device=device)
            padding_mask = ~token_mask_cat

            attn_records: Optional[List[Intermediates]] = [] if return_attn else None
            x = tokens_cat
            for layer in self.layers:
                x, attn = layer(
                    x,
                    attn_mask=causal_mask,
                    key_padding_mask=padding_mask,
                    return_attn=return_attn,
                )
                if return_attn and attn_records is not None:
                    attn_records.append(attn)

            last_indices = self._last_valid_indices(token_mask_cat)
            batch_idx = torch.arange(B, device=device)
            last_hidden = x[batch_idx, last_indices]
        else:
            total_len = tokens_cat.size(1)
            cached_len = int(cache.cached_len)
            if cached_len > total_len:
                raise ValueError("CausalOrderPlanner cache length exceeds token length.")
            key_padding_mask = ~token_mask_cat
            valid_lens = token_mask_cat.to(dtype=torch.long).sum(dim=1)
            if cache.cached_valid_lens is not None:
                if cache.cached_valid_lens.shape != valid_lens.shape:
                    raise ValueError("CausalOrderPlanner cache valid-length tensor shape mismatch.")
                decreased = valid_lens < cache.cached_valid_lens
                if bool(decreased.any()):
                    bad_rows = decreased.nonzero(as_tuple=False).flatten().tolist()
                    raise ValueError(
                        "CausalOrderPlanner cache valid length decreased; append-only cache was violated "
                        f"(bad_rows={bad_rows})."
                    )
            if cached_len == 0:
                attn_mask = self._build_causal_mask(total_len, device=device)
                x = tokens_cat
                for layer, layer_cache in zip(self.layers, cache.layer_states):
                    x, _ = layer(
                        x,
                        attn_mask=attn_mask,
                        key_padding_mask=key_padding_mask,
                        return_attn=False,
                        cache=layer_cache,
                    )
                last_indices = self._last_valid_indices(token_mask_cat)
                batch_idx = torch.arange(B, device=device)
                last_hidden = x[batch_idx, last_indices]
                cache.last_hidden = last_hidden
                cache.cached_len = total_len
                cache.key_padding_mask = key_padding_mask
                cache.cached_valid_lens = valid_lens
            else:
                delta = total_len - cached_len
                if delta == 0:
                    if cache.last_hidden is None:
                        cache.layer_states = [CausalSelfAttentionCache() for _ in self.layers]
                        cache.key_padding_mask = None
                        cache.cached_len = 0
                        cache.cached_valid_lens = None
                        cache.last_hidden = None
                        return self.forward(
                            history,
                            history_idx,
                            candidate_mask,
                            condition,
                            history_mask=history_mask,
                            cache=None,
                            return_attn=False,
                        )
                    if cache.cached_valid_lens is not None and bool(
                        (valid_lens != cache.cached_valid_lens).any()
                    ):
                        raise ValueError(
                            "CausalOrderPlanner cache valid lengths changed without appending tokens."
                        )
                    last_hidden = cache.last_hidden
                else:
                    new_tokens = tokens_cat[:, cached_len:, :]
                    new_token_mask = token_mask_cat[:, cached_len:]
                    if delta > 1:
                        causal_mask = self._build_causal_mask(total_len, device=device)
                        attn_mask = causal_mask[-delta:, :]
                    else:
                        attn_mask = None
                    x = new_tokens
                    for layer, layer_cache in zip(self.layers, cache.layer_states):
                        x, _ = layer(
                            x,
                            attn_mask=attn_mask,
                            key_padding_mask=key_padding_mask,
                            return_attn=False,
                            cache=layer_cache,
                        )
                    if cache.last_hidden is None:
                        cache.layer_states = [CausalSelfAttentionCache() for _ in self.layers]
                        cache.key_padding_mask = None
                        cache.cached_len = 0
                        cache.cached_valid_lens = None
                        cache.last_hidden = None
                        return self.forward(
                            history,
                            history_idx,
                            candidate_mask,
                            condition,
                            history_mask=history_mask,
                            cache=None,
                            return_attn=False,
                        )
                    update_mask = new_token_mask.any(dim=1)
                    if bool(update_mask.any()):
                        rel_pos = torch.arange(delta, device=device, dtype=torch.long).unsqueeze(0)
                        rel_pos = rel_pos.expand(B, -1)
                        rel_last = torch.where(
                            new_token_mask,
                            rel_pos,
                            torch.full_like(rel_pos, -1),
                        ).max(dim=1).values.clamp_min(0)
                        batch_idx = torch.arange(B, device=device)
                        candidate_hidden = x[batch_idx, rel_last]
                        last_hidden = torch.where(
                            update_mask.unsqueeze(-1),
                            candidate_hidden,
                            cache.last_hidden,
                        )
                    else:
                        last_hidden = cache.last_hidden
                    cache.last_hidden = last_hidden
                    cache.cached_len = total_len
                    cache.key_padding_mask = key_padding_mask
                    cache.cached_valid_lens = valid_lens

        effective_candidate_mask = self._effective_candidate_mask(
            candidate_mask=candidate_mask,
            history_idx=history_idx,
            history_mask=history_mask,
        )

        # Build sampling logits in fp32 and fail fast on non-finite rows.
        # CUDA categorical sampling can assert on NaN/Inf probability rows; raise
        # a clear error before sampling to avoid opaque device-side asserts.
        logits = self._apply_head(last_hidden).to(dtype=torch.float32)
        mask_fill = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~effective_candidate_mask, mask_fill)
        finite_rows = torch.isfinite(logits).all(dim=1)
        if not bool(finite_rows.all()):
            bad_rows = torch.nonzero(~finite_rows, as_tuple=False).view(-1)
            preview = bad_rows[:8].tolist()
            raise FloatingPointError(
                "CausalOrderPlanner produced non-finite logits before sampling "
                f"(bad_rows={preview}, total_bad={int((~finite_rows).sum().item())})."
            )

        dist = Categorical(logits=logits)
        value = logits.new_zeros(B)

        if return_attn:
            snapshot = PointerAttentionSnapshot(
                attn_layers=attn_records or [],
                history_indices=history_idx.detach().clone(),
                query_positions=last_indices.detach().clone(),
            )
            return dist, value, snapshot
        return dist, value

    def sequence_logits(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Return per-step logits for the full history sequence.

        The logits at step t are computed from the hidden state at the
        corresponding causal position (start token for t=0, history token t-1
        for t>0).
        """
        device = history.device
        B, L = history.shape[0], history.shape[1]

        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(torch.bool)

        if L == 0:
            return history.new_empty(B, 0, self.num_patches)

        history_proj = self.to_latent(history)
        safe_idx = history_idx.clamp(min=0)
        pos = self._positional_lookup(safe_idx).to(
            dtype=history_proj.dtype, device=history_proj.device
        )
        history_tokens = history_proj + pos
        history_tokens = torch.where(
            history_mask.unsqueeze(-1),
            history_tokens,
            torch.zeros_like(history_tokens),
        )

        tokens: List[torch.Tensor] = []
        token_mask: List[torch.Tensor] = []
        cond_tokens, cond_mask = _encode_condition_tokens(
            condition,
            batch_size=B,
            use_class_conditioning=self.use_class_conditioning,
            class_token=self.class_token,
            device=device,
            dtype=history_tokens.dtype,
        )
        if cond_tokens is not None and cond_mask is not None:
            tokens.append(cond_tokens)
            token_mask.append(cond_mask)

        start = self.start_token.to(device=device, dtype=history_tokens.dtype)
        tokens.append(start.expand(B, 1, -1))
        token_mask.append(torch.ones(B, 1, device=device, dtype=torch.bool))

        tokens.append(history_tokens)
        token_mask.append(history_mask)

        tokens_cat = torch.cat(tokens, dim=1)
        token_mask_cat = torch.cat(token_mask, dim=1)

        causal_mask = self._build_causal_mask(tokens_cat.size(1), device=device)
        padding_mask = ~token_mask_cat

        x = tokens_cat
        for layer in self.layers:
            x, _ = layer(
                x,
                attn_mask=causal_mask,
                key_padding_mask=padding_mask,
                return_attn=False,
            )

        # Use the hidden state at the end of each prefix *before* the next action.
        # This aligns with rollout, where the policy is evaluated on the current history.
        start_pos = cond_mask.size(1) if cond_mask is not None else 0
        step_positions = torch.arange(L, device=device) + start_pos
        step_hidden = x[:, step_positions]

        logits = self._apply_head(step_hidden)
        return logits


class BidirectionalPlanner(nn.Module):
    """ViT-style planner that scores all patch locations from bidirectional history context."""

    SUPPORTED_POSITIONAL_EMBEDDINGS = {"learned", "sinusoidal"}

    def __init__(
        self,
        N_patches: int,
        dim_patch: int,
        n_classes: int = 10,
        pointer_d: int = 256,
        pointer_depth: int = 4,
        pointer_n_heads: int = 8,
        pointer_ff_mult: float = 4.0,
        pointer_dropout: float = 0.1,
        pointer_flash: bool = False,  # unused; kept for config compatibility
        positional_embedding: str = "sinusoidal",
        output_head: str = "linear",
        use_class_conditioning: bool = True,
        action_k: int = 1,
    ) -> None:
        super().__init__()
        self.dim_model = int(pointer_d)
        self.num_patches = int(N_patches)
        self.use_class_conditioning = bool(use_class_conditioning)
        self.action_k = int(action_k)
        if self.action_k < 1:
            raise ValueError("action_k must be >= 1.")
        self.n_prefix_tokens = 1  # [CLS]-like state token
        self.n_condition_tokens = 1 if self.use_class_conditioning else 0

        self.to_latent = nn.Linear(dim_patch, self.dim_model)
        self.state_token = nn.Parameter(
            torch.randn(1, 1, self.dim_model) * (self.dim_model ** -0.5)
        )
        if self.use_class_conditioning:
            self.class_token = nn.Embedding(n_classes, self.dim_model)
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
            self.position_map = nn.Parameter(torch.randn(self.num_patches, self.dim_model))
        else:
            sinusoidal = PointerPlanner._build_sinusoidal_embeddings(self.num_patches, self.dim_model)
            self.register_buffer("position_map", sinusoidal, persistent=False)

        head_type = str(output_head).lower()
        if head_type not in {"dot", "linear"}:
            raise ValueError("output_head must be 'dot' or 'linear'.")
        self.output_head = head_type
        if self.action_k > 1 and self.output_head != "linear":
            raise ValueError("action_k > 1 currently requires output_head='linear'.")
        if self.output_head == "linear":
            norm_layer = getattr(nn, "RMSNorm", nn.LayerNorm)
            self.head_norm = norm_layer(self.dim_model)
            out_dim = self.num_patches if self.action_k == 1 else self.action_k * self.num_patches
            self.head = nn.Linear(self.dim_model, out_dim)
        else:
            self.register_module("head_norm", None)
            self.register_module("head", None)

        ff_hidden = int(self.dim_model * pointer_ff_mult)
        self.layers = nn.ModuleList(
            [
                _CausalSelfAttentionBlock(
                    dim=self.dim_model,
                    heads=pointer_n_heads,
                    ff_hidden=ff_hidden,
                    dropout=pointer_dropout,
                )
                for _ in range(pointer_depth)
            ]
        )

    def init_kv_cache(self) -> None:
        # The token set changes with every new observation, so cache reuse is omitted.
        return None

    def _positional_lookup(self, indices: torch.Tensor) -> torch.Tensor:
        if self.positional_embedding == "learned":
            return self.position_map[indices]
        assert self.position_map is not None
        return self.position_map[indices]

    def _apply_head(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.output_head == "linear":
            assert self.head_norm is not None
            assert self.head is not None
            normed = self.head_norm(hidden)
            logits = self.head(normed)
            if self.action_k == 1:
                return logits
            return logits.view(*logits.shape[:-1], self.action_k, self.num_patches)
        if self.positional_embedding == "learned":
            pos_all = self.position_map
        else:
            pos_all = self.position_map.to(device=hidden.device, dtype=hidden.dtype)
        scale = math.sqrt(self.dim_model)
        return torch.matmul(hidden, pos_all.t()) / scale

    def _history_tokens(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        history_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L = history.shape[0], history.shape[1]
        if L == 0:
            return history.new_zeros(B, 0, self.dim_model)
        history_proj = self.to_latent(history)
        safe_idx = history_idx.clamp(min=0)
        pos = self._positional_lookup(safe_idx).to(
            dtype=history_proj.dtype,
            device=history_proj.device,
        )
        tokens = history_proj + pos
        tokens = torch.where(history_mask.unsqueeze(-1), tokens, torch.zeros_like(tokens))
        return tokens

    def _encode_state(
        self,
        history_tokens: torch.Tensor,
        history_mask: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[Intermediates]], int]:
        device = history_tokens.device
        B = history_tokens.shape[0]

        tokens: List[torch.Tensor] = []
        token_mask: List[torch.Tensor] = []
        cond_tokens, cond_mask = _encode_condition_tokens(
            condition,
            batch_size=B,
            use_class_conditioning=self.use_class_conditioning,
            class_token=self.class_token,
            device=device,
            dtype=history_tokens.dtype,
        )
        if cond_tokens is not None and cond_mask is not None:
            tokens.append(cond_tokens)
            token_mask.append(cond_mask)

        state_token = self.state_token.to(device=device, dtype=history_tokens.dtype)
        tokens.append(state_token.expand(B, 1, -1))
        token_mask.append(torch.ones(B, 1, device=device, dtype=torch.bool))

        tokens.append(history_tokens)
        token_mask.append(history_mask)

        tokens_cat = torch.cat(tokens, dim=1)
        token_mask_cat = torch.cat(token_mask, dim=1)
        padding_mask = ~token_mask_cat

        attn_records: Optional[List[Intermediates]] = [] if return_attn else None
        x = tokens_cat
        for layer in self.layers:
            x, attn = layer(
                x,
                attn_mask=None,
                key_padding_mask=padding_mask,
                return_attn=return_attn,
                cache=None,
            )
            if return_attn and attn_records is not None:
                attn_records.append(attn)

        state_pos = cond_mask.size(1) if cond_mask is not None else 0
        state_hidden = x[:, state_pos]
        return state_hidden, attn_records, state_pos

    def forward(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        candidate_mask: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
        cache: Optional[Any] = None,
        return_attn: bool = False,
        return_sequence_logits: bool = False,
        **_: Any,
    ) -> (
        Tuple[Categorical, torch.Tensor]
        | Tuple[Categorical, torch.Tensor, PointerAttentionSnapshot]
        | torch.Tensor
    ):
        del cache  # kept in signature for planner API compatibility
        device = history.device
        B = history.shape[0]

        if history.shape[1] != history_idx.shape[1]:
            raise ValueError("history and history_idx lengths must match.")

        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(torch.bool)

        if return_sequence_logits:
            if return_attn:
                raise ValueError(
                    "return_attn is not supported when return_sequence_logits=True."
                )
            return self.sequence_logits(
                history,
                history_idx,
                condition,
                history_mask=history_mask,
            )

        candidate_mask = candidate_mask.to(torch.bool)
        if not torch.all(candidate_mask.any(dim=1)):
            raise RuntimeError("BidirectionalPlanner received a state with no available actions.")

        history_tokens = self._history_tokens(history, history_idx, history_mask)
        state_hidden, attn_records, state_pos = self._encode_state(
            history_tokens,
            history_mask,
            condition,
            return_attn=return_attn,
        )

        logits = self._apply_head(state_hidden)
        if self.action_k == 1:
            mask_fill = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(~candidate_mask, mask_fill)
            dist: Categorical | SequentialMaskedKDistribution = Categorical(logits=logits)
        else:
            dist = SequentialMaskedKDistribution(logits=logits, candidate_mask=candidate_mask)
        value = logits.new_zeros(B)

        if return_attn:
            snapshot = PointerAttentionSnapshot(
                attn_layers=attn_records or [],
                history_indices=history_idx.detach().clone(),
                query_positions=torch.full(
                    (B,),
                    int(state_pos),
                    device=device,
                    dtype=torch.long,
                ),
            )
            return dist, value, snapshot
        return dist, value

    def sequence_logits(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Return per-step logits for the full history sequence.

        Step t uses a bidirectional encoder over the observed prefix history[:t].
        """
        B, L = history.shape[0], history.shape[1]
        if L == 0:
            if self.action_k == 1:
                return history.new_empty(B, 0, self.num_patches)
            return history.new_empty(B, 0, self.action_k, self.num_patches)

        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(torch.bool)

        history_tokens = self._history_tokens(history, history_idx, history_mask)
        logits_steps: List[torch.Tensor] = []
        for t in range(L):
            prefix_tokens = history_tokens[:, :t, :]
            prefix_mask = history_mask[:, :t]
            state_hidden, _, _ = self._encode_state(
                prefix_tokens,
                prefix_mask,
                condition,
                return_attn=False,
            )
            logits_steps.append(self._apply_head(state_hidden).unsqueeze(1))

        return torch.cat(logits_steps, dim=1)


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
            torch.full_like(
                candidate_mask,
                torch.finfo(torch.float32).min,
                dtype=torch.float32,
            ),
        ))
        value = torch.zeros(B, device=device, dtype=torch.float32)
        return dist, value


class LegacyPointerPolicy(nn.Module):
    """Pointer policy that assumes a single learned query (original behavior)."""

    def __init__(self, d=256, N_patches=None, use_value_head: bool = False):
        super().__init__()
        self.logit_norm = nn.RMSNorm(d)
        self.logit_head = nn.Linear(d, N_patches)   # per-candidate score
        self.value_head = nn.Linear(d, 1) if use_value_head else None   # state-value

    def forward(self, cand_feats, mask):
        """
        cand_feats: (B, 1, d) features for the single candidate query
        mask:       (B, N_patches) bool, True = unobserved / valid candidate
        """
        mask_bool = mask.to(torch.bool)
        if not torch.all(mask_bool.any(dim=1)):
            raise RuntimeError("LegacyPointerPolicy received a state with no available actions.")

        normed_feats = self.logit_norm(cand_feats)
        logits = self.logit_head(normed_feats).squeeze(-1)  # (B, 1, N_patches)
        mask_fill = torch.finfo(logits.dtype).min
        logits = logits.masked_fill(~mask_bool.unsqueeze(1), mask_fill)
        if logits.shape[1] != 1:
            raise RuntimeError("LegacyPointerPolicy expects a single query.")
        logits = logits.squeeze(1)  # (B, N_patches)
        if not torch.isfinite(logits).all():
            raise RuntimeError("LegacyPointerPolicy produced non-finite logits.")
        dist = Categorical(logits=logits)
        if self.value_head is not None:
            value = self.value_head(cand_feats.mean(dim=1)).squeeze(-1)  # (B,)
        else:
            value = cand_feats.new_zeros(cand_feats.shape[0])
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
        output_head: str = "linear",
        use_class_conditioning: bool = True,
    ):
        super().__init__()
        self.num_patches = int(N_patches)
        self.to_latent = nn.Linear(dim_patch, pointer_d)
        self.encoder = ArbitraryOrderDecoder(
            dim_latent=pointer_d,
            depth=pointer_depth,
            heads=pointer_n_heads,
            ff_mult=pointer_ff_mult,
            dropout=pointer_dropout,
            flash=pointer_flash,
            causal=True,
        )
        head_type = str(output_head).lower()
        if head_type not in {"linear", "dot"}:
            raise ValueError("output_head must be 'linear' or 'dot'.")
        self.output_head = head_type
        if self.output_head == "linear":
            self.pointer_policy = LegacyPointerPolicy(d=pointer_d, N_patches=N_patches, use_value_head=False)
        else:
            self.register_module("pointer_policy", None)

        self.mask_token = nn.Parameter(
            torch.randn(1, 1, pointer_d) * (pointer_d ** -0.5)
        )
        self.use_class_conditioning = bool(use_class_conditioning)
        self.n_prefix_tokens = 0
        self.n_condition_tokens = 1 if self.use_class_conditioning else 0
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

    def _apply_dot_head(self, encoded: torch.Tensor) -> torch.Tensor:
        if self.positional_embedding == "learned":
            pos_all = self.position_embeddings.weight
        else:
            assert self.sinusoidal_positions is not None
            pos_all = self.sinusoidal_positions
        pos_all = pos_all.to(device=encoded.device, dtype=encoded.dtype)
        scale = math.sqrt(encoded.size(-1))
        return torch.matmul(encoded, pos_all.t()) / scale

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
        return_sequence_logits: bool = False,
        **_: Any,
    ):
        device = history.device
        B = history.shape[0]
        pointer_d = self.mask_token.size(-1)

        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(torch.bool)

        if return_sequence_logits:
            if return_attn:
                raise ValueError(
                    "return_attn is not supported when return_sequence_logits=True."
                )
            return self.sequence_logits(
                history,
                history_idx,
                condition,
                history_mask=history_mask,
            )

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

        cond_tokens, cond_mask = _encode_condition_tokens(
            condition,
            batch_size=B,
            use_class_conditioning=self.use_class_conditioning,
            class_token=self.class_token,
            device=device,
            dtype=history_context.dtype,
        )
        if cond_tokens is not None and cond_mask is not None:
            history_context = torch.cat([cond_tokens, history_context], dim=1)
            context_mask = torch.cat([cond_mask, context_mask], dim=1)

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

        if self.output_head == "linear":
            assert self.pointer_policy is not None
            dist, value = self.pointer_policy(encoded, candidate_mask)
        else:
            logits = self._apply_dot_head(encoded).squeeze(1)
            mask_fill = torch.finfo(logits.dtype).min
            logits = logits.masked_fill(~candidate_mask, mask_fill)
            dist = Categorical(logits=logits)
            value = logits.new_zeros(B)

        if return_attn:
            snapshot = PointerAttentionSnapshot(
                attn_layers=attn_layers or [],
                history_indices=history_idx.detach().clone(),
            )
            return dist, value, snapshot
        return dist, value

    def sequence_logits(
        self,
        history: torch.Tensor,
        history_idx: torch.Tensor,
        condition: Optional[torch.Tensor],
        *,
        history_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Return per-step logits for the full history sequence.

        Each query token is the learned mask token and attends to a causal
        prefix of the history (and optional class conditioning).
        """
        device = history.device
        B, T = history.shape[0], history.shape[1]
        if T == 0:
            return history.new_empty(B, 0, self.num_patches)

        if history_mask is None:
            history_mask = history_idx >= 0
        history_mask = history_mask.to(torch.bool)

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

        n_cond = 0
        cond_tokens, cond_mask = _encode_condition_tokens(
            condition,
            batch_size=B,
            use_class_conditioning=self.use_class_conditioning,
            class_token=self.class_token,
            device=device,
            dtype=history_context.dtype,
        )
        if cond_tokens is not None and cond_mask is not None:
            history_context = torch.cat([cond_tokens, history_context], dim=1)
            context_mask = torch.cat([cond_mask, context_mask], dim=1)
            n_cond = int(cond_mask.size(1))

        queries = self.mask_token.expand(B, T, -1)
        context_len = history_context.shape[1]
        query_positions = torch.arange(T, device=device).unsqueeze(-1)
        context_positions = torch.arange(context_len, device=device).unsqueeze(0)
        base_mask = context_positions < (n_cond + query_positions)
        attn_mask = base_mask.unsqueeze(0).unsqueeze(0).expand(B, -1, -1, -1)

        encoded, _ = self.encoder(
            x=queries,
            context=history_context,
            context_mask=context_mask,
            attn_mask=attn_mask,
            return_attn=False,
            cache=None,
        )

        if self.output_head == "linear":
            assert self.pointer_policy is not None
            logits = self.pointer_policy.logit_head(
                self.pointer_policy.logit_norm(encoded)
            )
        else:
            logits = self._apply_dot_head(encoded)
        return logits


def _encode_condition_tokens(
    condition: Optional[torch.Tensor],
    *,
    batch_size: int,
    use_class_conditioning: bool,
    class_token: Optional[nn.Embedding],
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """
    Encode class-label conditioning into tokens + mask.

    Supported forms:
      - (B,) class labels
    """
    if not use_class_conditioning or condition is None:
        return None, None
    if not torch.is_tensor(condition):
        raise TypeError("condition must be a torch.Tensor when conditioning is enabled.")

    cond = condition.to(device=device)
    if cond.dim() == 0:
        cond = cond.view(1)

    if cond.dim() == 1:
        if class_token is None:
            raise ValueError("Class token embedding is not configured.")
        cond = cond.to(dtype=torch.long)
        if cond.numel() == 1 and batch_size > 1:
            cond = cond.expand(batch_size)
        if cond.numel() != batch_size:
            raise ValueError("Number of condition labels must match batch size.")
        tokens = class_token(cond).to(dtype=dtype).unsqueeze(1)
        mask = torch.ones(batch_size, 1, device=device, dtype=torch.bool)
        return tokens, mask

    raise ValueError(
        "Condition tensor must be (B,) class labels when conditioning is enabled."
    )
