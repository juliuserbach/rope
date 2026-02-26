from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.vae import DiagonalGaussianDistribution


def _group_norm(num_channels: int) -> nn.GroupNorm:
    groups = min(32, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.GroupNorm(groups, num_channels, eps=1e-6, affine=True)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm1 = _group_norm(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = _group_norm(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return self.skip(x) + h


class SpatialSelfAttention(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads.")
        self.channels = channels
        self.num_heads = num_heads
        self.norm = _group_norm(channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_norm = self.norm(x)
        qkv = self.qkv(x_norm)
        q, k, v = torch.chunk(qkv, 3, dim=1)

        head_dim = c // self.num_heads
        q = q.view(b, self.num_heads, head_dim, h * w).permute(0, 1, 3, 2)
        k = k.view(b, self.num_heads, head_dim, h * w)
        attn = torch.matmul(q, k) * (head_dim ** -0.5)
        attn = torch.softmax(attn, dim=-1)

        v = v.view(b, self.num_heads, head_dim, h * w).permute(0, 1, 3, 2)
        out = torch.matmul(attn, v)
        out = out.permute(0, 1, 3, 2).contiguous().view(b, c, h, w)
        out = self.proj(out)
        return x + out


class LocalPatchEncoder(nn.Module):
    """
    Strictly local patch encoder:
    each latent location depends only on one non-overlapping patch.
    """

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        latent_dim: int = 128,
        hidden_dims: Sequence[int] = (1024, 1024),
        variational: bool = True,
    ):
        super().__init__()
        if patch_size <= 0:
            raise ValueError("patch_size must be positive.")
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.latent_dim = int(latent_dim)
        self.variational = bool(variational)

        patch_dim = self.in_channels * self.patch_size * self.patch_size
        mlp_layers: list[nn.Module] = []
        prev = patch_dim
        for width in hidden_dims:
            mlp_layers.append(nn.Linear(prev, int(width)))
            mlp_layers.append(nn.SiLU())
            prev = int(width)
        out_dim = self.latent_dim * (2 if self.variational else 1)
        mlp_layers.append(nn.Linear(prev, out_dim))
        self.patch_mlp = nn.Sequential(*mlp_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B,C,H,W), got {tuple(x.shape)}.")
        b, c, h, w = x.shape
        if c != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {c}.")
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f"Input size {(h, w)} must be divisible by patch_size {self.patch_size}."
            )

        gh = h // self.patch_size
        gw = w // self.patch_size
        patches = (
            x.unfold(2, self.patch_size, self.patch_size)
            .unfold(3, self.patch_size, self.patch_size)
            .permute(0, 2, 3, 1, 4, 5)
            .contiguous()
            .view(b, gh * gw, -1)
        )
        encoded = self.patch_mlp(patches.view(b * gh * gw, -1))
        encoded = encoded.view(b, gh, gw, -1).permute(0, 3, 1, 2).contiguous()
        return encoded


class LDMishLocalPatchEncoder(nn.Module):
    """
    Patch-local encoder with an LDM-like conv/residual hierarchy.
    Each latent grid location still depends only on one non-overlapping patch.
    """

    def __init__(
        self,
        in_channels: int = 3,
        patch_size: int = 16,
        latent_dim: int = 16,
        base_channels: int = 128,
        ch_mult: Sequence[int] = (1, 1, 2, 2),
        num_res_blocks: int = 2,
        attn_resolutions: Sequence[int] = (4,),
        attn_heads: int = 8,
    ):
        super().__init__()
        if patch_size <= 0:
            raise ValueError("patch_size must be positive.")
        if not ch_mult:
            raise ValueError("ch_mult must be non-empty.")
        num_downsamples = len(ch_mult) - 1
        if patch_size % (2**num_downsamples) != 0:
            raise ValueError(
                "patch_size must be divisible by 2 ** (len(ch_mult) - 1). "
                f"Got patch_size={patch_size}, ch_mult={tuple(ch_mult)}."
            )

        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.latent_dim = int(latent_dim)
        self.base_channels = int(base_channels)
        self.num_resolutions = len(ch_mult)
        self.num_res_blocks = int(num_res_blocks)
        self.attn_resolutions = tuple(int(r) for r in attn_resolutions)

        self.conv_in = nn.Conv2d(self.in_channels, self.base_channels, kernel_size=3, padding=1)

        curr_res = self.patch_size
        in_ch_mult = (1,) + tuple(ch_mult)
        self.down = nn.ModuleList()
        block_in = self.base_channels
        for level in range(self.num_resolutions):
            blocks = nn.ModuleList()
            attn = nn.ModuleList()
            block_in = self.base_channels * in_ch_mult[level]
            block_out = self.base_channels * ch_mult[level]
            for _ in range(self.num_res_blocks):
                blocks.append(ResidualBlock(block_in, block_out))
                block_in = block_out
                if curr_res in self.attn_resolutions:
                    attn.append(SpatialSelfAttention(block_in, num_heads=attn_heads))
            down = nn.Module()
            down.block = blocks
            down.attn = attn
            if level != self.num_resolutions - 1:
                down.downsample = nn.Conv2d(block_in, block_in, kernel_size=3, stride=2, padding=1)
                curr_res //= 2
            self.down.append(down)

        self.mid = nn.Module()
        self.mid.block_1 = ResidualBlock(block_in, block_in)
        self.mid.attn_1 = SpatialSelfAttention(block_in, num_heads=attn_heads)
        self.mid.block_2 = ResidualBlock(block_in, block_in)

        self.norm_out = _group_norm(block_in)
        self.conv_out = nn.Conv2d(block_in, 2 * self.latent_dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B,C,H,W), got {tuple(x.shape)}.")
        b, c, h, w = x.shape
        if c != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels, got {c}.")
        if h % self.patch_size != 0 or w % self.patch_size != 0:
            raise ValueError(
                f"Input size {(h, w)} must be divisible by patch_size {self.patch_size}."
            )

        gh = h // self.patch_size
        gw = w // self.patch_size
        patches = (
            x.unfold(2, self.patch_size, self.patch_size)
            .unfold(3, self.patch_size, self.patch_size)
            .permute(0, 2, 3, 1, 4, 5)
            .contiguous()
            .view(b * gh * gw, c, self.patch_size, self.patch_size)
        )

        h_local = self.conv_in(patches)
        for level in range(self.num_resolutions):
            for block_idx in range(self.num_res_blocks):
                h_local = self.down[level].block[block_idx](h_local)
                if len(self.down[level].attn) > block_idx:
                    h_local = self.down[level].attn[block_idx](h_local)
            if level != self.num_resolutions - 1:
                h_local = self.down[level].downsample(h_local)

        h_local = self.mid.block_1(h_local)
        h_local = self.mid.attn_1(h_local)
        h_local = self.mid.block_2(h_local)
        h_local = self.conv_out(F.silu(self.norm_out(h_local)))
        h_local = F.adaptive_avg_pool2d(h_local, output_size=(1, 1))

        h_local = h_local.view(b, gh, gw, -1).permute(0, 3, 1, 2).contiguous()
        return h_local


class GlobalDecoder(nn.Module):
    """
    Global decoder ("stitcher"):
    consumes full latent grid and uses padded convs + attention to smooth seams.
    """

    def __init__(
        self,
        latent_dim: int = 128,
        out_channels: int = 3,
        patch_size: int = 16,
        base_channels: int = 256,
        min_channels: int = 64,
        num_res_blocks: int = 2,
        attn_stages: Sequence[int] = (0, 1),
        num_heads: int = 8,
    ):
        super().__init__()
        if patch_size <= 0 or patch_size & (patch_size - 1):
            raise ValueError("patch_size must be a positive power of two.")
        self.patch_size = int(patch_size)
        self.num_upsamples = int(math.log2(self.patch_size))

        self.conv_in = nn.Conv2d(latent_dim, base_channels, kernel_size=3, padding=1)

        stages: list[nn.Module] = []
        in_ch = base_channels
        for stage_idx in range(self.num_upsamples + 1):
            if stage_idx <= 1:
                out_ch = base_channels
            else:
                out_ch = max(min_channels, base_channels // (2 ** (stage_idx - 1)))

            blocks: list[nn.Module] = []
            for block_idx in range(num_res_blocks):
                block_in = in_ch if block_idx == 0 else out_ch
                blocks.append(ResidualBlock(block_in, out_ch))
                in_ch = out_ch
            if stage_idx in attn_stages:
                blocks.append(SpatialSelfAttention(out_ch, num_heads=num_heads))
            if stage_idx < self.num_upsamples:
                blocks.append(nn.Upsample(scale_factor=2.0, mode="nearest"))
                blocks.append(nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1))
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)

        self.norm_out = _group_norm(in_ch)
        self.conv_out = nn.Conv2d(in_ch, out_channels, kernel_size=3, padding=1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z)
        for stage in self.stages:
            h = stage(h)
        h = self.conv_out(F.silu(self.norm_out(h)))
        return torch.tanh(h)


class IslandAutoencoderKL(nn.Module):
    """
    Patch-local encoder + global decoder KL-VAE.
    Includes 1x1 latent adapters (`quant_conv` / `post_quant_conv`) to match
    the latent interface used by IslandAutoencoderKLV2.
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        patch_size: int = 16,
        latent_dim: int = 128,
        encoder_hidden_dims: Sequence[int] = (1024, 1024),
        decoder_base_channels: int = 256,
        decoder_min_channels: int = 64,
        decoder_num_res_blocks: int = 2,
        decoder_attn_stages: Sequence[int] = (0, 1),
        decoder_attn_heads: int = 8,
        use_variational: bool = True,
        scale_factor: float = 1.0,
        ckpt_path: str | None = None,
    ):
        super().__init__()
        self.embed_dim = int(latent_dim)
        self.patch_size = int(patch_size)
        self.use_variational = bool(use_variational)
        self.scale_factor = float(scale_factor)
        self.scaling_factor = float(scale_factor)

        self.encoder = LocalPatchEncoder(
            in_channels=in_channels,
            patch_size=patch_size,
            latent_dim=latent_dim,
            hidden_dims=encoder_hidden_dims,
            variational=use_variational,
        )
        self.decoder = GlobalDecoder(
            latent_dim=latent_dim,
            out_channels=out_channels,
            patch_size=patch_size,
            base_channels=decoder_base_channels,
            min_channels=decoder_min_channels,
            num_res_blocks=decoder_num_res_blocks,
            attn_stages=decoder_attn_stages,
            num_heads=decoder_attn_heads,
        )
        quant_channels = self.embed_dim * (2 if self.use_variational else 1)
        self.quant_conv = nn.Conv2d(quant_channels, quant_channels, kernel_size=1)
        self.post_quant_conv = nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=1)

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

    def init_from_ckpt(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("model")
            if state_dict is None:
                state_dict = checkpoint.get("state_dict")
            if state_dict is None:
                state_dict = checkpoint.get("vae")
            if state_dict is None:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        msg = self.load_state_dict(state_dict, strict=False)
        adapter_keys = {
            "quant_conv.weight",
            "quant_conv.bias",
            "post_quant_conv.weight",
            "post_quant_conv.bias",
        }
        missing_non_adapter = [k for k in msg.missing_keys if k not in adapter_keys]
        if missing_non_adapter or msg.unexpected_keys:
            raise RuntimeError(
                "Checkpoint load failed for IslandAutoencoderKL.\n"
                f"Missing keys (excluding latent adapters): {missing_non_adapter}\n"
                f"Unexpected keys: {msg.unexpected_keys}"
            )
        if isinstance(checkpoint, dict):
            scale = checkpoint.get("scale_factor", checkpoint.get("scaling_factor"))
            if scale is not None:
                self.scale_factor = float(scale)
                self.scaling_factor = float(scale)
        print("Loaded IslandAutoencoderKL checkpoint.")
        print("Missing keys:")
        print(msg.missing_keys)
        print("Unexpected keys:")
        print(msg.unexpected_keys)
        print(f"Restored from {path}")

    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        encoded = self.encoder(x)
        encoded = self.quant_conv(encoded)
        if self.use_variational:
            moments = encoded
            return DiagonalGaussianDistribution(moments)
        mean = encoded
        logvar = torch.zeros_like(mean)
        moments = torch.cat([mean, logvar], dim=1)
        return DiagonalGaussianDistribution(moments, deterministic=True)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.post_quant_conv(z)
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor,
        *,
        sample_posterior: bool = True,
        return_posterior: bool = False,
    ):
        posterior = self.encode(x)
        z = posterior.sample() if sample_posterior else posterior.mode()
        recon = self.decode(z)
        if return_posterior:
            return recon, posterior
        return recon


class IslandAutoencoderKLV2(nn.Module):
    """
    More expressive island VAE:
    - local patch encoder with LDM-like residual hierarchy
    - global decoder stitcher
    - 1x1 latent adapters matching AutoencoderKL's quant path
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        patch_size: int = 16,
        latent_dim: int = 16,
        encoder_base_channels: int = 128,
        encoder_ch_mult: Sequence[int] = (1, 1, 2, 2),
        encoder_num_res_blocks: int = 2,
        encoder_attn_resolutions: Sequence[int] = (4,),
        encoder_attn_heads: int = 8,
        decoder_base_channels: int = 256,
        decoder_min_channels: int = 64,
        decoder_num_res_blocks: int = 2,
        decoder_attn_stages: Sequence[int] = (0, 1),
        decoder_attn_heads: int = 8,
        use_variational: bool = True,
        scale_factor: float = 1.0,
        ckpt_path: str | None = None,
    ):
        super().__init__()
        self.embed_dim = int(latent_dim)
        self.patch_size = int(patch_size)
        self.use_variational = bool(use_variational)
        self.scale_factor = float(scale_factor)
        self.scaling_factor = float(scale_factor)

        self.encoder = LDMishLocalPatchEncoder(
            in_channels=in_channels,
            patch_size=patch_size,
            latent_dim=latent_dim,
            base_channels=encoder_base_channels,
            ch_mult=encoder_ch_mult,
            num_res_blocks=encoder_num_res_blocks,
            attn_resolutions=encoder_attn_resolutions,
            attn_heads=encoder_attn_heads,
        )
        self.decoder = GlobalDecoder(
            latent_dim=latent_dim,
            out_channels=out_channels,
            patch_size=patch_size,
            base_channels=decoder_base_channels,
            min_channels=decoder_min_channels,
            num_res_blocks=decoder_num_res_blocks,
            attn_stages=decoder_attn_stages,
            num_heads=decoder_attn_heads,
        )

        mult = 2 if self.use_variational else 1
        self.quant_conv = nn.Conv2d(2 * self.embed_dim, mult * self.embed_dim, kernel_size=1)
        self.post_quant_conv = nn.Conv2d(self.embed_dim, self.embed_dim, kernel_size=1)

        if ckpt_path is not None:
            self.init_from_ckpt(ckpt_path)

    def init_from_ckpt(self, path: str) -> None:
        checkpoint = torch.load(path, map_location="cpu")
        if isinstance(checkpoint, dict):
            state_dict = checkpoint.get("model")
            if state_dict is None:
                state_dict = checkpoint.get("state_dict")
            if state_dict is None:
                state_dict = checkpoint.get("vae")
            if state_dict is None:
                state_dict = checkpoint
        else:
            state_dict = checkpoint
        msg = self.load_state_dict(state_dict, strict=True)
        if isinstance(checkpoint, dict):
            scale = checkpoint.get("scale_factor", checkpoint.get("scaling_factor"))
            if scale is not None:
                self.scale_factor = float(scale)
                self.scaling_factor = float(scale)
        print("Loaded IslandAutoencoderKLV2 checkpoint.")
        print("Missing keys:")
        print(msg.missing_keys)
        print("Unexpected keys:")
        print(msg.unexpected_keys)
        print(f"Restored from {path}")

    def encode(self, x: torch.Tensor) -> DiagonalGaussianDistribution:
        h = self.encoder(x)
        moments = self.quant_conv(h)
        if not self.use_variational:
            moments = torch.cat((moments, torch.ones_like(moments)), dim=1)
        return DiagonalGaussianDistribution(moments)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z = self.post_quant_conv(z)
        return self.decoder(z)

    def forward(
        self,
        x: torch.Tensor,
        *,
        sample_posterior: bool = True,
        return_posterior: bool = False,
    ):
        posterior = self.encode(x)
        z = posterior.sample() if sample_posterior else posterior.mode()
        recon = self.decode(z)
        if return_posterior:
            return recon, posterior
        return recon
