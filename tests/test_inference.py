"""Verify deterministic controlled DDIM inference and retarget-compatible NPZ output."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.inference import generate_motion
from paramimic.models.diffusion import ControlledDiffusion


class ToyDenoiser(torch.nn.Module):
    """Minimal denoiser with four hookable blocks matching ControlledDiffusion."""

    def __init__(self, width: int = 16):
        super().__init__()
        self.input_projection = torch.nn.Linear(613, width)
        self.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(4)])
        self.output_projection = torch.nn.Linear(width, 613)

    def forward(self, motion, conditioning, timesteps):
        hidden = self.input_projection(motion)
        for block in self.blocks:
            hidden = block(hidden)
        return self.output_projection(hidden)


def make_toy_bundle():
    denoiser = ToyDenoiser(width=16)
    return dict(
        denoiser=denoiser,
        injection_layers=denoiser.blocks,
        backbone_width=16,
        mean=torch.zeros(613),
        std=torch.ones(613),
        text_mean=torch.zeros(512),
        text_std=torch.ones(512),
        alphas=torch.linspace(0.95, 0.1, 10),
        sha256="toy",
    )


class InferenceTests(unittest.TestCase):
    def test_generate_motion_writes_retarget_compatible_npz(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            rest_positions = np.zeros((52, 3), dtype=np.float32)
            rest_positions[1, 1] = 0.1
            rest_positions[2, 1] = -0.1
            skeleton_path = root / "skeleton.npz"
            np.savez(
                skeleton_path,
                J=rest_positions,
                parents=np.arange(52, dtype=np.int64) - 1,
                height=1.7,
            )

            model_config = OmegaConf.create(
                dict(
                    _target_="paramimic.models.temporal_film.WholeBodyTemporalFiLMControl",
                    condition_width=8,
                    command_hidden_width=8,
                    residual_hidden_widths=[12],
                )
            )
            bundle = make_toy_bundle()
            trained = ControlledDiffusion(bundle, model_config)
            checkpoint_path = root / "step_000010.pt"
            torch.save({"step": 10, "adapter": trained.adapter_state()}, checkpoint_path)

            output_path = root / "reach.npz"
            config = OmegaConf.create(
                dict(
                    backbone={"_target_": "unused"},
                    model=model_config,
                    checkpoint=str(checkpoint_path),
                    skeleton=str(skeleton_path),
                    task="reach",
                    command=[0.2, -0.22, 0.18],
                    frames=20,
                    prompt_index=0,
                    seed=7,
                    ddim_steps=4,
                    check_bounds=True,
                    device="cpu",
                    threads=1,
                    output=str(output_path),
                )
            )

            prompts_path = ROOT / "data/task_prompts.npz"
            with patch("paramimic.inference.instantiate", return_value=bundle):
                saved_path, measured = generate_motion(config, prompts_path)

            self.assertEqual(saved_path, output_path)
            self.assertEqual(measured.shape, (3,))
            with np.load(saved_path, allow_pickle=False) as archive:
                self.assertEqual(archive["motion"].shape, (20, 205))
                self.assertEqual(float(archive["fps"]), 20.0)
                self.assertEqual(archive["joints"].shape, (20, 24, 3))
                self.assertEqual(archive["world_positions"].shape, (20, 24, 3))
                self.assertEqual(archive["world_rotations"].shape, (20, 22, 3, 3))
                self.assertEqual(str(archive["task"]), "reach")
                np.testing.assert_allclose(
                    archive["command"], np.array([0.2, -0.22, 0.18], dtype=np.float32)
                )


if __name__ == "__main__":
    unittest.main()
