"""Evaluation modules for generators, VAE, and policy."""

from __future__ import annotations

from typing import Any

__all__ = [
    "evaluate",
    "log_eval_samples",
    "log_vae_reconstructions",
    "evaluate_vae_reconstruction",
]


def __getattr__(name: str) -> Any:
    if name in {"evaluate", "log_eval_samples", "log_vae_reconstructions"}:
        from .generator_eval import evaluate, log_eval_samples, log_vae_reconstructions

        mapping = {
            "evaluate": evaluate,
            "log_eval_samples": log_eval_samples,
            "log_vae_reconstructions": log_vae_reconstructions,
        }
        return mapping[name]
    if name == "evaluate_vae_reconstruction":
        from .vae_eval import evaluate_vae_reconstruction

        return evaluate_vae_reconstruction
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")
