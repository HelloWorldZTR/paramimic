"""Check that fixed AMASS crops reach the training loader as train clips."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.data.portable import PortableDataset
from paramimic.data.rehydrate import rehydrate


class RehydrateTests(unittest.TestCase):
    def test_annotated_crops_and_mirror(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            rest_positions = np.zeros((52, 3), dtype=np.float32)
            rest_positions[1, 1] = 0.1
            rest_positions[2, 1] = -0.1
            skeleton = root / "skeleton.npz"
            np.savez(
                skeleton,
                J=rest_positions,
                parents=np.zeros(52, dtype=np.int64),
                height=1.7,
            )
            frames = np.arange(16, dtype=np.float32)
            np.savez(
                root / "recording.npz",
                poses=np.zeros((len(frames), 66), dtype=np.float32),
                trans=np.stack((0.1 * frames, frames * 0, 0.01 * frames), axis=-1),
                mocap_framerate=20,
            )
            annotations = root / "clips.jsonl"
            rows = [
                {
                    "source": "recording.npz",
                    "start_frame": 3,
                    "stop_frame": 10,
                    "task": "walk",
                },
                {
                    "source": "recording.npz",
                    "start_frame": 5,
                    "stop_frame": 10,
                    "task": "walk",
                    "mirror": True,
                },
            ]
            annotations.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = root / "bundle"

            self.assertEqual(
                rehydrate(
                    annotations,
                    root,
                    skeleton,
                    ROOT / "data/task_prompts.npz",
                    output,
                ),
                2,
            )
            dataset = PortableDataset([output], ["walk"])
            self.assertEqual([row["split"] for row in dataset.rows], ["train", "train"])
            batch = dataset.batch([0, 1], "cpu", [0, 0])
            self.assertEqual(batch["lengths"].tolist(), [7, 5])
            torch.testing.assert_close(
                batch["motion"][0, :7, 0], 0.01 * torch.arange(3, 10)
            )
            torch.testing.assert_close(
                batch["motion"][1, :5, 0], 0.01 * torch.arange(5, 10)
            )
            torch.testing.assert_close(batch["motion"][0, :7, 1], torch.full((7,), 0.1))
            torch.testing.assert_close(
                batch["motion"][1, :5, 1], torch.full((5,), -0.1)
            )
            self.assertEqual(batch["tx"].shape, (2, 512))
            self.assertEqual(batch["local"].shape, (2, 7, 408))


if __name__ == "__main__":
    unittest.main()
