import unittest

import torch
from torch import nn

from src.mar_heads import (
    DiffLossHeadAdapter,
    FlowMatchHeadAdapter,
    build_mar_head,
)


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

    def log_prob(self, x, z, **kwargs):
        del kwargs
        pred = self.net(z)
        return -(x - pred).pow(2).mean(dim=-1)


class _DummyMAR(nn.Module):
    def __init__(self):
        super().__init__()
        self.diffloss = _DummyDiffLoss(target_channels=8, z_channels=8)
        self.decoder_norm = nn.LayerNorm(8)


class TestMARHeadFactory(unittest.TestCase):
    def test_diffloss_factory_uses_mar_module(self) -> None:
        mar = _DummyMAR()
        bundle = build_mar_head(
            mar=mar,
            head_cfg={"type": "diffloss"},
            target_channels=8,
            z_channels=8,
            legacy_diffloss_d=3,
            legacy_diffloss_w=64,
            legacy_num_sampling_steps=16,
            grad_checkpointing=False,
        )
        self.assertEqual(bundle.head_type, "diffloss")
        self.assertIs(bundle.module, mar.diffloss)
        self.assertIsInstance(bundle.adapter, DiffLossHeadAdapter)

    def test_flowmatch_factory_builds_internal_head(self) -> None:
        mar = _DummyMAR()
        bundle = build_mar_head(
            mar=mar,
            head_cfg={
                "type": "flowmatch",
                "depth": 2,
                "width": 16,
                "num_sampling_steps": 4,
            },
            target_channels=8,
            z_channels=8,
            legacy_diffloss_d=3,
            legacy_diffloss_w=64,
            legacy_num_sampling_steps=16,
            grad_checkpointing=False,
        )
        self.assertEqual(bundle.head_type, "flowmatch")
        self.assertIsInstance(bundle.adapter, FlowMatchHeadAdapter)
        self.assertTrue(hasattr(bundle.module, "num_sampling_steps"))

    def test_meanflow_is_reserved(self) -> None:
        mar = _DummyMAR()
        with self.assertRaises(NotImplementedError):
            build_mar_head(
                mar=mar,
                head_cfg={"type": "meanflow"},
                target_channels=8,
                z_channels=8,
                legacy_diffloss_d=3,
                legacy_diffloss_w=64,
                legacy_num_sampling_steps=16,
                grad_checkpointing=False,
            )


if __name__ == "__main__":
    unittest.main()
