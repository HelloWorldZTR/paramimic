"""Exercise online synthetic window selection and bin filling through the bundle API."""

import json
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

from paramimic.data.bundle import write_bundle
from paramimic.data.portable import PortableDataset
from paramimic.synthesize.generation import generate_synthetic


class FixedDenoiser(torch.nn.Module):
    def forward(self, motion, conditioning, timesteps):
        if set(conditioning) != {"mask", "tx"} or self.training:
            raise AssertionError(
                "Rollouts must use the backbone in text-only eval mode"
            )
        prediction = torch.zeros_like(motion)
        prediction[..., 0] = torch.arange(motion.shape[1])
        return prediction


class WalkingSkeleton:
    """A synthetic FK fixture with a continuous walk bracketed by static frames."""

    def __init__(self, path):
        time = np.arange(100, dtype=np.float32) / 20
        joints = np.zeros((100, 24, 3), dtype=np.float32)
        joints[:, :, 0] = time[:, None]
        joints[:, 0, 2] = 1
        joints[:, 1, 1], joints[:, 2, 1] = 0.1, -0.1
        joints[:, [16, 17], 2] = 1.5
        for foot, indices in enumerate(([7, 10], [8, 11])):
            phase = np.sin(2 * np.pi * time + foot * np.pi)
            joints[:, indices, 0] += 0.2 * phase[:, None]
            joints[:, indices, 2] = 0.05 * np.maximum(phase[:, None], 0)

        self.positions = torch.from_numpy(
            np.pad(joints, ((10, 10), (0, 0), (0, 0)), mode="edge")
        )

    def __call__(self, motion):
        return self.positions[motion[..., 0].long()]


class SyntheticTests(unittest.TestCase):
    def test_generate_crops_and_measures_only_for_missing_bins(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            prompts = ROOT / "data/task_prompts.npz"
            baseline = root / "real"
            source_row = {
                "source": "walking.npz",
                "task": "walk",
                "start_frame": 0,
                "stop_frame": 40,
            }
            canonical_motion = np.zeros((40, 205), dtype=np.float32)
            write_bundle(
                baseline,
                prompts,
                [(0, source_row, canonical_motion, np.array([1.5], dtype=np.float32))],
            )
            backbone = {
                "denoiser": FixedDenoiser(),
                "mean": torch.zeros(613),
                "std": torch.ones(613),
                "text_mean": torch.zeros(512),
                "text_std": torch.ones(512),
                "alphas": torch.tensor([0.9, 0.5]),
            }
            output = root / "generated"
            config = OmegaConf.create(
                {
                    "backbone": {},
                    "device": "cpu",
                    "skeleton": "fixture",
                    "seed": 42,
                    "tasks": ["walk"],
                    "train_dataset": str(baseline),
                    "output": str(output),
                    "bins": {"count": 2, "target": 1},
                    "policies": {
                        "walk": OmegaConf.load(
                            ROOT / "config/synthetic_rules/walk.yaml"
                        )
                    },
                    "generation": {
                        "frames": 120,
                        "ddim_steps": 2,
                        "batch_size": 1,
                        "max_rollouts_per_task": 3,
                        "max_clips_per_rollout": 3,
                    },
                }
            )
            with (
                patch(
                    "paramimic.synthesize.generation.instantiate", return_value=backbone
                ),
                patch("paramimic.synthesize.generation.Skeleton", WalkingSkeleton),
            ):
                count = generate_synthetic(config, prompts)
            self.assertEqual(count, 1)
            index = json.loads((output / "portable.json").read_text())
            report = index["bin_fill"]["walk"]
            self.assertEqual(report["initial_counts"], [[0, 1]])
            self.assertEqual(report["final_counts"], [[1, 1]])
            self.assertEqual(report["rollouts"], 1)
            episode = index["episodes"][0]
            self.assertEqual(episode["split"], "train")
            self.assertLess(episode["stop_frame"] - episode["start_frame"], 120)

            dataset = PortableDataset([baseline, output], ["walk"])
            batch = dataset.batch([0, 1], "cpu", [0, 0])
            self.assertEqual(batch["source"], ["amass", "synthetic"])
            self.assertAlmostEqual(batch["quantity"][1, 0].item(), 1.0, delta=0.05)

            # If the baseline fills the quota, no checkpoint needs to be loaded.
            config.bins.count = 1
            config.output = str(root / "already_full")
            with patch("paramimic.synthesize.generation.instantiate") as load_backbone:
                self.assertEqual(generate_synthetic(config, prompts), 0)
                load_backbone.assert_not_called()


if __name__ == "__main__":
    unittest.main()
