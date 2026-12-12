"""Check the paper grid, error aggregation and variable-length command sweeps."""

from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hydra import compose, initialize_config_dir
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.benchmark.metrics import command_scores, mean_scores, motion_quality
from paramimic.benchmark.runner import evaluate_task
from paramimic.data.io import read_jsonl
from paramimic.data.text import read_task_templates
from paramimic.tasks import TASK_NAMES, get_task


class BenchmarkTests(unittest.TestCase):
    def test_adapter_experiments_share_training_settings(self):
        widths = {
            "temporal_film": [384, 368],
            "adaln": [384, 368],
            "cross_attention": [368, 320],
            "mlp": [448, 384],
        }
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
            default = compose(config_name="train")
            for name, hidden_widths in widths.items():
                with self.subTest(experiment=name):
                    train = compose(
                        config_name="train", overrides=[f"experiment={name}"]
                    )
                    self.assertEqual(train.run_name, name)
                    self.assertEqual(
                        train.model,
                        compose(config_name="infer", overrides=[f"model={name}"]).model,
                    )
                    self.assertEqual(train.model.residual_hidden_widths, hidden_widths)
                    for key in (
                        "seed",
                        "data",
                        "stage",
                        "loss",
                        "scheduler",
                        "benchmark",
                    ):
                        self.assertEqual(train[key], default[key])

    def test_default_recipe_and_grid(self):
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
            train = compose(config_name="train")
            standalone = compose(config_name="benchmark_motion")
        self.assertEqual(train.benchmark, standalone.benchmark)
        self.assertEqual(train.seed, 20261031)
        self.assertEqual(train.loss.command_weight, 0.5)
        self.assertEqual(len(train.data.roots), 2)
        self.assertEqual(train.stage.eval_every, 5000)
        self.assertEqual(train.benchmark.seeds, [1928, 1938, 1948])
        self.assertEqual(train.benchmark.ddim_steps, 50)
        rows = read_jsonl(ROOT / train.benchmark.commands)
        counts = Counter(row["task"] for row in rows)
        expected = dict.fromkeys(TASK_NAMES, 30)
        expected.update(turn=300, reach=1704)
        self.assertEqual(counts, expected)
        self.assertEqual(
            {row["frames"] for row in rows if row["task"] == "reach"}, {49}
        )
        self.assertEqual(sum(get_task(name).dimensions for name in counts), 16)

    def test_individual_errors_joint_success_and_macro_weights(self):
        turn = get_task("turn")
        targets = np.array([[-1.0, 1.0], [1.0, 1.5]])
        # Opposite angle errors cancel in the mean response, but both trials fail.
        measured = np.broadcast_to(targets, (1, 2, 2, 2)).copy()
        measured[0, 0, :, 0] += 1.42
        measured[0, 1, :, 0] -= 1.42
        scores = command_scores(turn, targets, measured)
        self.assertAlmostEqual(scores["nmae"], 0.1)
        self.assertLess(scores["parameters"]["angle"]["r2"], 0)
        self.assertEqual(scores["success_10"], 0)
        self.assertEqual(mean_scores(scores["parameters"].values())["success_10"], 0.5)

        walk = np.array([[0.5], [1.5]])
        perfect = command_scores(get_task("walk"), walk, walk[None, None])
        self.assertAlmostEqual(mean_scores([scores, perfect])["nmae"], 0.05)
        components = [*scores["parameters"].values(), *perfect["parameters"].values()]
        self.assertAlmostEqual(mean_scores(components)["nmae"], 0.2 / 3)

    def test_turn_uses_shared_noise_shape_and_real_lengths(self):
        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT / "config")):
            config = compose(config_name="benchmark_motion").benchmark
        config.batch_size = 1
        config.seeds = [1928]
        with np.load(ROOT / "data/task_prompts.npz") as archive:
            templates = {"turn": read_task_templates(archive, "turn")}
        rows = [
            dict(command=[-1.0, 1.0], frames=20),
            dict(command=[1.0, 1.5], frames=40),
        ]
        lengths = []

        def sample(model, batch, seeds, steps):
            self.assertEqual(seeds, [1928])
            self.assertEqual(batch["mask"].shape, (1, 40))
            lengths.append(int(batch["mask"].sum()))
            return torch.zeros(1, 40, 24, 3)

        model = torch.nn.Module()
        model.register_buffer("mean", torch.zeros(1))
        with (
            TemporaryDirectory() as directory,
            patch("paramimic.benchmark.runner.sample_controlled", sample),
        ):
            evaluate_task(
                model,
                torch.nn.Identity(),
                templates,
                get_task("turn"),
                rows,
                config,
                Path(directory),
            )
            with np.load(Path(directory) / "turn.npz") as archive:
                self.assertEqual(archive["measured"].shape, (3, 1, 2, 2))
        self.assertEqual(lengths, [20, 40] * 3)

    def test_quality_ignores_padding_and_missing_contact(self):
        positions = torch.zeros(2, 4, 24, 3)
        positions[1, :, :, 2] = 1.0
        positions[:, 3] = -100
        mask = torch.tensor([[True, True, True, False]] * 2)
        quality = motion_quality(positions, mask)
        self.assertEqual(quality["contact_coverage"].tolist(), [1.0, 0.0])
        self.assertTrue(quality["foot_skating_ratio"][1].isnan())
        self.assertEqual(quality["foot_penetration_ratio"].sum(), 0)
        self.assertEqual(quality["joint_acceleration_rms_m_s2"].sum(), 0)
