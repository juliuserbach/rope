from __future__ import annotations

import torch
from torch import nn


def _maybe_spectral_norm(module: nn.Module, enabled: bool) -> nn.Module:
    if enabled:
        return nn.utils.spectral_norm(module)
    return module


class PatchDiscriminator(nn.Module):
    """
    Patch-based discriminator adapted from Paella/VQGAN-style implementations.
    """

    def __init__(
        self,
        in_channels: int = 3,
        cond_channels: int = 0,
        hidden_channels: int = 512,
        depth: int = 6,
        use_spectral_norm: bool = True,
        use_sigmoid: bool = False,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1.")
        if hidden_channels < 8:
            raise ValueError("hidden_channels must be >= 8.")

        d = max(depth - 3, 3)
        first_out = max(8, hidden_channels // (2**d))
        layers: list[nn.Module] = [
            _maybe_spectral_norm(
                nn.Conv2d(
                    in_channels,
                    first_out,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                ),
                enabled=use_spectral_norm,
            ),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        for i in range(depth - 1):
            c_in = max(8, hidden_channels // (2 ** max((d - i), 0)))
            c_out = max(8, hidden_channels // (2 ** max((d - 1 - i), 0)))
            layers.append(
                _maybe_spectral_norm(
                    nn.Conv2d(c_in, c_out, kernel_size=3, stride=2, padding=1),
                    enabled=use_spectral_norm,
                )
            )
            layers.append(nn.InstanceNorm2d(c_out))
            layers.append(nn.LeakyReLU(0.2, inplace=True))

        self.encoder = nn.Sequential(*layers)
        head_in = hidden_channels + cond_channels if cond_channels > 0 else hidden_channels
        self.head = nn.Conv2d(head_in, 1, kernel_size=1)
        self.use_sigmoid = bool(use_sigmoid)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        features = self.encoder(x)
        if cond is not None:
            cond_map = cond.view(cond.size(0), cond.size(1), 1, 1).expand(
                -1, -1, features.size(-2), features.size(-1)
            )
            features = torch.cat([features, cond_map], dim=1)
        logits = self.head(features)
        if self.use_sigmoid:
            return torch.sigmoid(logits)
        return logits
