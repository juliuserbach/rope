import unittest
from unittest.mock import patch

import torch
from torch import nn

from src.mar_generator import ExternalMARGenerator


class _DummyDiffLoss(nn.Module):
    def __init__(self, target_channels: int, z_channels: int):
        super().__init__()
        self.net = nn.Linear(z_channels, target_channels)

    def forward(self, target, z, mask=None):
        loss = (self.net(z) - target).pow(2).mean(dim=-1)
        if mask is not None:
            return (loss * mask).sum() / mask.sum().clamp_min(1.0)
        return loss.mean()

    def sample(self, z, temperature=1.0, cfg=1.0):
        del temperature, cfg
        return self.net(z)

    def sample_with_log_prob(self, z, **kwargs):
        del kwargs
        x = self.sample(z)
        log_prob = -x.pow(2).mean(dim=-1)
        return x, log_prob

    def sample_with_log_prob_compiled(self, z, **kwargs):
        return self.sample_with_log_prob(z, **kwargs)

    def log_prob(self, x, z, **kwargs):
        del kwargs
        pred = self.net(z)
        return -(x - pred).pow(2).mean(dim=-1)

    def log_prob_compiled(self, x, z, **kwargs):
        return self.log_prob(x, z, **kwargs)


class _DummyMAR(nn.Module):
    def __init__(
        self,
        img_size=2,
        vae_stride=1,
        patch_size=1,
        encoder_embed_dim=8,
        decoder_embed_dim=8,
        vae_embed_dim=8,
        class_num=4,
        diffloss_d=2,
        diffloss_w=16,
        num_sampling_steps="8",
        **kwargs,
    ):
        super().__init__()
        del kwargs, diffloss_d, diffloss_w, num_sampling_steps
        self.vae_embed_dim = int(vae_embed_dim)
        self.patch_size = int(patch_size)
        self.img_size = int(img_size)
        self.vae_stride = int(vae_stride)
        self.seq_h = self.seq_w = int(self.img_size // self.vae_stride // self.patch_size)
        self.seq_len = int(self.seq_h * self.seq_w)
        self.token_embed_dim = int(self.vae_embed_dim * self.patch_size**2)
        self.num_classes = int(class_num)

        self.class_emb = nn.Embedding(self.num_classes, int(encoder_embed_dim))
        self.fake_latent = nn.Parameter(torch.zeros(1, int(encoder_embed_dim)))
        self.encoder_proj = nn.Linear(self.token_embed_dim, self.token_embed_dim)
        self.decoder_proj = nn.Linear(self.token_embed_dim, int(decoder_embed_dim))
        self.decoder_norm = nn.LayerNorm(int(decoder_embed_dim))
        self.diffloss = _DummyDiffLoss(target_channels=self.token_embed_dim, z_channels=int(decoder_embed_dim))

    def patchify(self, x):
        bsz, c, h, w = x.shape
        return x.reshape(bsz, c, h * w).transpose(1, 2)

    def unpatchify(self, x):
        bsz, seq_len, c = x.shape
        side = int(seq_len**0.5)
        return x.transpose(1, 2).reshape(bsz, c, side, side)

    def forward_mae_encoder(self, x, mask, class_embedding):
        del mask, class_embedding
        return self.encoder_proj(x)

    def forward_mae_decoder(self, x, mask):
        del mask
        return self.decoder_norm(self.decoder_proj(x))

    def sample_orders(self, bsz):
        return torch.arange(self.seq_len, dtype=torch.long).unsqueeze(0).expand(bsz, -1)

    def random_masking(self, x, orders):
        del orders
        bsz, seq, _ = x.shape
        mask = torch.zeros(bsz, seq, device=x.device, dtype=x.dtype)
        if seq > 0:
            mask[:, 0] = 1.0
        return mask


class TestExternalMARGenerator(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)

    def _build_generator(self, *, head_cfg=None, use_class_conditioning: bool = False):
        with patch("src.mar_generator.MAR", _DummyMAR):
            return ExternalMARGenerator(
                N_patches=4,
                dim_patch=8,
                patch_size=1,
                n_classes=4,
                dim_latent=8,
                use_class_conditioning=use_class_conditioning,
                img_size=2,
                vae_stride=1,
                encoder_embed_dim=8,
                encoder_depth=1,
                encoder_num_heads=1,
                decoder_embed_dim=8,
                decoder_depth=1,
                decoder_num_heads=1,
                mlp_ratio=2.0,
                vae_embed_dim=8,
                mask_ratio_min=0.5,
                label_drop_prob=0.0,
                mar_num_classes=4,
                attn_dropout=0.0,
                proj_dropout=0.0,
                buffer_size=2,
                diffloss_d=2,
                diffloss_w=16,
                num_sampling_steps=8,
                diffusion_batch_mul=1,
                grad_checkpointing=False,
                head=head_cfg,
            )

    def test_class_conditioning_rejects_negative_labels(self) -> None:
        gen = self._build_generator(
            head_cfg={"type": "flowmatch", "depth": 2, "width": 16, "num_sampling_steps": 4},
            use_class_conditioning=True,
        )
        bsz, seq, dim = 2, 3, 8
        history = torch.randn(bsz, seq, dim)
        history_idx = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        query_idx = history_idx.clone()
        target = torch.randn(bsz, seq, dim)
        labels = torch.tensor([0, -1], dtype=torch.long)

        with self.assertRaisesRegex(ValueError, "negative"):
            gen.train_step(
                history=history,
                history_idx=history_idx,
                query_idx=query_idx,
                condition=labels,
                target=target,
                history_mask=None,
            )

    def test_train_step_supports_per_step_loss_mask_flowmatch(self) -> None:
        gen = self._build_generator(
            head_cfg={"type": "flowmatch", "depth": 2, "width": 16, "num_sampling_steps": 4}
        )
        bsz, seq, dim = 2, 3, 8
        history = torch.randn(bsz, seq, dim)
        history_idx = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        query_idx = history_idx.clone()
        target = torch.randn(bsz, seq, dim)
        loss_mask = torch.tensor([[True, False, True], [True, True, False]], dtype=torch.bool)

        per_step = gen.train_step(
            history=history,
            history_idx=history_idx,
            query_idx=query_idx,
            condition=None,
            target=target,
            history_mask=None,
            return_per_step=True,
            loss_mask=loss_mask,
        )
        self.assertEqual(per_step.shape, (bsz, seq))
        self.assertTrue(torch.isfinite(per_step).all().item())
        self.assertTrue(torch.equal(per_step[~loss_mask], torch.zeros_like(per_step[~loss_mask])))

        per_sample = gen.train_step(
            history=history,
            history_idx=history_idx,
            query_idx=query_idx,
            condition=None,
            target=target,
            history_mask=None,
            return_per_sample=True,
            loss_mask=loss_mask,
        )
        self.assertEqual(per_sample.shape, (bsz,))
        self.assertTrue(torch.isfinite(per_sample).all().item())

    def test_mar_forward_loss_flowmatch(self) -> None:
        gen = self._build_generator(
            head_cfg={"type": "flowmatch", "depth": 2, "width": 16, "num_sampling_steps": 4}
        )
        tokens = torch.randn(2, 4, 8)
        loss = gen.mar_forward_loss(patch_tokens=tokens, condition=None)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_meanflow_guidance_train_step_and_mar_forward(self) -> None:
        gen = self._build_generator(
            head_cfg={
                "type": "meanflow",
                "depth": 2,
                "width": 16,
                "num_sampling_steps": 4,
                "guidance": {
                    "enabled": True,
                    "omega": 2.0,
                    "kappa": 0.0,
                    "uncond_prob": 0.1,
                },
            },
            use_class_conditioning=True,
        )
        bsz, seq, dim = 2, 3, 8
        history = torch.randn(bsz, seq, dim)
        history_idx = torch.tensor([[0, 1, 2], [1, 2, 3]], dtype=torch.long)
        query_idx = history_idx.clone()
        target = torch.randn(bsz, seq, dim)
        labels = torch.tensor([0, 1], dtype=torch.long)
        per_step = gen.train_step(
            history=history,
            history_idx=history_idx,
            query_idx=query_idx,
            condition=labels,
            target=target,
            history_mask=None,
            return_per_step=True,
        )
        self.assertEqual(per_step.shape, (bsz, seq))
        self.assertTrue(torch.isfinite(per_step).all().item())

        tokens = torch.randn(2, 4, 8)
        loss = gen.mar_forward_loss(patch_tokens=tokens, condition=labels)
        self.assertEqual(loss.ndim, 0)
        self.assertTrue(torch.isfinite(loss).item())

    def test_wrapper_state_dict_roundtrip_flowmatch(self) -> None:
        gen1 = self._build_generator(
            head_cfg={"type": "flowmatch", "depth": 2, "width": 16, "num_sampling_steps": 4}
        )
        payload = gen1.state_dict()
        self.assertTrue(any(k.startswith("mar.") for k in payload.keys()))
        self.assertTrue(any(k.startswith("flow_head.") for k in payload.keys()))

        gen2 = self._build_generator(
            head_cfg={"type": "flowmatch", "depth": 2, "width": 16, "num_sampling_steps": 4}
        )
        result = gen2.load_state_dict(payload, strict=True)
        self.assertEqual(len(result.missing_keys), 0)
        self.assertEqual(len(result.unexpected_keys), 0)

        key = next(iter(gen1.flow_head.state_dict().keys()))
        torch.testing.assert_close(
            gen1.flow_head.state_dict()[key],
            gen2.flow_head.state_dict()[key],
        )

    def test_load_raw_external_format(self) -> None:
        gen = self._build_generator(head_cfg={"type": "diffloss"})
        raw_state = {k: v.detach().clone() for k, v in gen.mar.state_dict().items()}

        with torch.no_grad():
            param = next(gen.mar.parameters())
            original = param.detach().clone()
            param.add_(1.0)
            self.assertFalse(torch.allclose(param, original))

        result = gen.load_state_dict(raw_state, strict=True)
        self.assertEqual(len(result.missing_keys), 0)
        self.assertEqual(len(result.unexpected_keys), 0)

        with torch.no_grad():
            restored = next(gen.mar.parameters())
            torch.testing.assert_close(restored, original)


if __name__ == "__main__":
    unittest.main()
