import unittest
import importlib.util
from pathlib import Path

import torch
from torch import nn

_PARAM_SCOPING_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "training" / "param_scoping.py"
)
_SPEC = importlib.util.spec_from_file_location("param_scoping", _PARAM_SCOPING_PATH)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError(f"Failed to load param_scoping module from {_PARAM_SCOPING_PATH}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)

apply_generator_trainable_scope = _MODULE.apply_generator_trainable_scope
collect_trainable_parameters = _MODULE.collect_trainable_parameters
normalize_generator_trainable_scope = _MODULE.normalize_generator_trainable_scope


class _DummyGenerator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Linear(4, 4)
        self.flow_head = nn.Linear(4, 4)


class TestParamScoping(unittest.TestCase):
    def test_normalize_scope_rejects_invalid(self) -> None:
        with self.assertRaises(ValueError):
            normalize_generator_trainable_scope("invalid")

    def test_apply_scope_all(self) -> None:
        gen = _DummyGenerator()
        for param in gen.parameters():
            param.requires_grad_(False)

        apply_generator_trainable_scope(gen, scope="all")
        self.assertTrue(all(param.requires_grad for param in gen.parameters()))

    def test_apply_scope_flow_head_only(self) -> None:
        gen = _DummyGenerator()
        apply_generator_trainable_scope(gen, scope="flow_head_only")

        backbone_trainable = [p.requires_grad for p in gen.backbone.parameters()]
        head_trainable = [p.requires_grad for p in gen.flow_head.parameters()]
        self.assertTrue(all(flag is False for flag in backbone_trainable))
        self.assertTrue(all(flag is True for flag in head_trainable))

        trainable = collect_trainable_parameters(gen)
        expected_numel = sum(int(p.numel()) for p in gen.flow_head.parameters())
        self.assertEqual(sum(int(p.numel()) for p in trainable), expected_numel)


if __name__ == "__main__":
    unittest.main()
