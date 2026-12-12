"""Unit tests for the shared Unitree G1 specification and reference utilities."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.g1.reference import (
    RobotReference,
    aligned_human_positions,
    load_reference,
    resample_reference,
    write_reference,
)
from paramimic.g1.spec import JOINT_NAMES, control_substeps


class G1ToolkitTests(unittest.TestCase):
    def test_reference_roundtrip_and_strict_scale(self):
        states = np.zeros((10, 7 + len(JOINT_NAMES)), dtype=np.float64)
        states[:, 3] = 1.0  # identity WXYZ quaternion
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "clip.npz"
            write_reference(path, states, scale=0.82, fps=50)
            loaded, scale = load_reference(path)
            self.assertEqual(loaded.fps, 50)
            self.assertAlmostEqual(scale, 0.82)
            np.testing.assert_allclose(loaded.qpos, states)

            # Missing smpl_scale must fail explicitly rather than silently defaulting.
            missing_scale_path = Path(temporary) / "no_scale.npz"
            np.savez(
                missing_scale_path,
                qpos=states,
                fps=np.float64(50.0),
                joint_names=np.asarray(JOINT_NAMES, dtype=str),
            )
            with self.assertRaises(ValueError):
                load_reference(missing_scale_path)

    def test_resample_reference_preserves_endpoints_and_unit_quaternions(self):
        states = np.zeros((11, 7 + len(JOINT_NAMES)), dtype=np.float64)
        states[:, 0] = np.linspace(0.0, 1.0, 11)
        angles = np.linspace(0.0, np.pi / 2, 11)
        states[:, 3] = np.cos(angles / 2)
        states[:, 6] = np.sin(angles / 2)
        reference = RobotReference(qpos=states, fps=20)
        resampled = resample_reference(reference, 50)
        self.assertEqual(resampled.fps, 50)
        self.assertEqual(len(resampled.qpos), 26)
        np.testing.assert_allclose(resampled.qpos[0], states[0], atol=1e-6)
        np.testing.assert_allclose(resampled.qpos[-1], states[-1], atol=1e-6)
        quat_norms = np.linalg.norm(resampled.qpos[:, 3:7], axis=-1)
        np.testing.assert_allclose(quat_norms, np.ones_like(quat_norms), atol=1e-6)

    def test_aligned_human_positions_is_differentiable_and_aligns_heading(self):
        # 24 joints rotated 90 deg around Z: left hip at (-0.1, 0), right hip at (0.1, 0)
        # so body forward is +Y and pelvis travels along +Y.
        points = torch.zeros((11, 24, 3), dtype=torch.float64, requires_grad=True)
        base = torch.zeros((11, 24, 3), dtype=torch.float64)
        base[:, :, 0] = 2.0
        base[:, :, 1] = -3.0 + torch.linspace(0.0, 0.5, 11)[:, None]
        base[:, 0, 2] = 0.9
        base[:, 1, 0] -= 0.1
        base[:, 2, 0] += 0.1
        aligned = aligned_human_positions(points + base, fps=50.0, scale=0.8, frames=5)
        self.assertEqual(tuple(aligned.shape), (5, 24, 3))
        # Displacement in aligned frame should be purely along +X.
        displacement = aligned[-1, 0] - aligned[0, 0]
        self.assertGreater(displacement[0].item(), 0.5)
        self.assertAlmostEqual(displacement[1].item(), 0.0, places=5)
        aligned.sum().backward()
        self.assertIsNotNone(points.grad)
        self.assertTrue(torch.isfinite(points.grad).all())

    def test_control_substeps_validation(self):
        self.assertEqual(control_substeps(0.005), 4)
        with self.assertRaises(ValueError):
            control_substeps(0.0)
        with self.assertRaises(ValueError):
            control_substeps(0.007)


if __name__ == "__main__":
    unittest.main()
