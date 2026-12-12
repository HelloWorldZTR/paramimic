"""Offline unit tests for scripts/download_assets.py."""

import io
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import download_assets


class DownloadAssetsTests(unittest.TestCase):
    def test_extract_archive_subdir_strips_prefix_and_keeps_nested_files(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            tarball_path = root / "sample.tar.gz"
            with tarfile.open(tarball_path, "w:gz") as archive:
                for member_name, payload in (
                    ("repo-abc123/assets/unitree_g1/g1_mocap_29dof.xml", b"<mujoco/>"),
                    ("repo-abc123/assets/unitree_g1/meshes/pelvis.stl", b"mesh-bytes"),
                    ("repo-abc123/other/ignored.txt", b"ignore-me"),
                ):
                    info = tarfile.TarInfo(name=member_name)
                    info.size = len(payload)
                    archive.addfile(info, io.BytesIO(payload))

            destination = root / "unitree_g1_gmr"
            download_assets.extract_archive_subdir(
                tarball_path, "assets/unitree_g1", destination
            )
            self.assertEqual(
                (destination / "g1_mocap_29dof.xml").read_bytes(), b"<mujoco/>"
            )
            self.assertEqual(
                (destination / "meshes" / "pelvis.stl").read_bytes(), b"mesh-bytes"
            )
            self.assertFalse((destination / "ignored.txt").exists())

    def test_build_skeleton_from_smplh_and_write_env(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            smplh_path = root / "SMPLH_NEUTRAL.npz"
            regressor = np.eye(52, 60, dtype=np.float32)
            template = np.arange(60 * 3, dtype=np.float32).reshape(60, 3) / 100.0
            kintree = np.zeros((2, 52), dtype=np.int64)
            kintree[0, 0] = 4294967295
            np.savez(
                smplh_path,
                J_regressor=regressor,
                v_template=template,
                kintree_table=kintree,
            )

            skeleton_path = download_assets.build_skeleton_from_smplh(
                smplh_path, root / "skeleton.npz"
            )
            with np.load(skeleton_path, allow_pickle=False) as archive:
                self.assertEqual(archive["J"].shape, (52, 3))
                self.assertEqual(archive["parents"].shape, (52,))
                self.assertEqual(int(archive["parents"][0]), -1)
                self.assertAlmostEqual(
                    float(archive["height"]),
                    download_assets.DEFAULT_REFERENCE_HEIGHT,
                    places=6,
                )

            env_path = download_assets.write_env_file(root, repo_root=root)
            env_text = env_path.read_text(encoding="utf-8")
            self.assertIn("export BACKBONE_CHECKPOINT=", env_text)
            self.assertIn("export SKELETON_ASSET=", env_text)
            self.assertIn("export GMR_ROBOT_XML=", env_text)
            self.assertIn("export TRACKER_ROBOT_XML=", env_text)

    def test_required_amass_subsets_reads_annotations(self):
        subsets = download_assets.required_amass_subsets()
        self.assertEqual(len(subsets), 16)
        self.assertIn("CMU", subsets)
        self.assertIn("KIT", subsets)


if __name__ == "__main__":
    unittest.main()
