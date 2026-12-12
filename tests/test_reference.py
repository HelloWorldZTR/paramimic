"""Replay conditioning layers against archived forward and gradient reference values."""

import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.models.adaln import WholeBodyAdaLNLayer
from paramimic.models.cross_attention import WholeBodyCrossAttentionMLPLayer
from paramimic.models.mlp import WholeBodyMLPLayer
from paramimic.models.temporal_film import WholeBodyTemporalFiLMLayer


def observe(kind):
    """Use learned, nonzero readouts so a zero adapter cannot pass the comparison."""
    constructors = dict(
        mlp=WholeBodyMLPLayer,
        adaln=WholeBodyAdaLNLayer,
        cross_attention=WholeBodyCrossAttentionMLPLayer,
        temporal_film=WholeBodyTemporalFiLMLayer,
    )
    torch.manual_seed(417)
    options = dict(attention_heads=2) if kind == "cross_attention" else {}
    layer = constructors[kind](16, 8, [12, 11], **options)
    with torch.no_grad():
        # Set all parameters to known values, including temporal and readout weights.
        for parameter in layer.parameters():
            parameter.uniform_(-0.3, 0.3)
    hidden = torch.randn(2, 7, 16, requires_grad=True)
    motion = torch.randn(2, 7, 205, requires_grad=True)
    command_shape = (2, 2, 8) if kind == "cross_attention" else (2, 8)
    commands = torch.randn(command_shape, requires_grad=True)
    time = torch.randn(2, 8, requires_grad=True)
    mask = torch.arange(7)[None] < torch.tensor([7, 4])[:, None]
    inputs = (hidden, motion, commands, time)
    prediction = layer(*inputs, mask) if kind == "temporal_film" else layer(*inputs)
    (prediction * torch.randn_like(prediction)).sum().backward()
    tensors = {
        "prediction": prediction,
        "motion_gradient": motion.grad,
        "command_gradient": commands.grad,
    }
    tensors.update(
        {name: parameter.grad for name, parameter in layer.named_parameters()}
    )
    return {
        name: values.detach().reshape(-1)[:: max(1, values.numel() // 24)].tolist()
        for name, values in tensors.items()
    }


class ReferenceTests(unittest.TestCase):
    def test_forward_and_backward(self):
        records = json.loads(
            (Path(__file__).parent / "fixtures" / "layer_reference.json").read_text()
        )
        for kind, expected in records.items():
            with self.subTest(model=kind), torch.random.fork_rng(devices=[]):
                actual = observe(kind)
                self.assertEqual(expected.keys(), actual.keys())
                for name in expected:
                    torch.testing.assert_close(
                        torch.tensor(actual[name]),
                        torch.tensor(expected[name]),
                        rtol=2e-4,
                        atol=2e-6,
                        msg=f"{kind}.{name}",
                    )


if __name__ == "__main__":
    unittest.main()
