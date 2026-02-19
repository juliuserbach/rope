"""GAN loss functions: generator/discriminator adversarial losses and adaptive weighting."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def set_requires_grad(module: torch.nn.Module, enabled: bool) -> None:
    """Enable/disable gradients for all module parameters."""
    for param in module.parameters():
        param.requires_grad_(enabled)


def compute_generator_adv_loss(
    fake_scores: torch.Tensor,
    *,
    loss_type: str,
    use_sigmoid_output: bool,
) -> torch.Tensor:
    """Generator adversarial term from discriminator fake scores."""
    if loss_type == "hinge":
        return -fake_scores.mean()
    if loss_type == "bce":
        target_real = torch.ones_like(fake_scores)
        if use_sigmoid_output:
            return F.binary_cross_entropy(fake_scores, target_real)
        return F.binary_cross_entropy_with_logits(fake_scores, target_real)
    raise ValueError(f"Unsupported GAN loss type '{loss_type}'.")


def compute_discriminator_adv_loss(
    real_scores: torch.Tensor,
    fake_scores: torch.Tensor,
    *,
    loss_type: str,
    use_sigmoid_output: bool,
) -> torch.Tensor:
    """Discriminator adversarial term from real/fake patch scores."""
    if loss_type == "hinge":
        real_loss = F.relu(1.0 - real_scores).mean()
        fake_loss = F.relu(1.0 + fake_scores).mean()
        return 0.5 * (real_loss + fake_loss)
    if loss_type == "bce":
        target_real = torch.ones_like(real_scores)
        target_fake = torch.zeros_like(fake_scores)
        if use_sigmoid_output:
            real_loss = F.binary_cross_entropy(real_scores, target_real)
            fake_loss = F.binary_cross_entropy(fake_scores, target_fake)
        else:
            real_loss = F.binary_cross_entropy_with_logits(real_scores, target_real)
            fake_loss = F.binary_cross_entropy_with_logits(fake_scores, target_fake)
        return 0.5 * (real_loss + fake_loss)
    raise ValueError(f"Unsupported GAN loss type '{loss_type}'.")


def resolve_vae_last_layer_parameter(vae: torch.nn.Module) -> torch.nn.Parameter | None:
    """Resolve a decoder 'last layer' parameter for adaptive GAN weighting."""
    decoder = getattr(vae, "decoder", None)
    if isinstance(decoder, torch.nn.Module):
        conv_out = getattr(decoder, "conv_out", None)
        if isinstance(conv_out, torch.nn.Conv2d):
            return conv_out.weight
        if isinstance(conv_out, torch.nn.Module):
            for name, param in conv_out.named_parameters():
                if "weight" in name:
                    return param
        for module in reversed(list(decoder.modules())):
            if isinstance(module, torch.nn.Conv2d):
                return module.weight
    trainable_params = [param for param in vae.parameters() if param.requires_grad]
    if trainable_params:
        return trainable_params[-1]
    return None


def compute_adaptive_gan_weight(
    *,
    reconstruction_loss: torch.Tensor,
    gan_loss: torch.Tensor,
    last_layer: torch.nn.Parameter | None,
    base_weight: float,
    eps: float,
    min_value: float,
    max_value: float,
) -> tuple[torch.Tensor, bool]:
    """
    LDM-style adaptive GAN scaling:
    d_weight = clamp(||grad(rec)|| / (||grad(gan)|| + eps), min, max) * base_weight
    """
    weight_base = torch.as_tensor(base_weight, device=gan_loss.device, dtype=gan_loss.dtype)
    if last_layer is None or not last_layer.requires_grad:
        return weight_base, False
    try:
        rec_grads = torch.autograd.grad(
            outputs=reconstruction_loss,
            inputs=last_layer,
            retain_graph=True,
            allow_unused=True,
        )[0]
        gan_grads = torch.autograd.grad(
            outputs=gan_loss,
            inputs=last_layer,
            retain_graph=True,
            allow_unused=True,
        )[0]
    except RuntimeError:
        return weight_base, False
    if rec_grads is None or gan_grads is None:
        return weight_base, False
    ratio = rec_grads.norm() / (gan_grads.norm() + float(eps))
    adaptive_weight = ratio.clamp(min=float(min_value), max=float(max_value)).detach() * weight_base
    return adaptive_weight, True
