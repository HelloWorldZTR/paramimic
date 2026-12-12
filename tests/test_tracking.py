"""Keep tracker goal windows inside each clip and verify the actor export."""

from dataclasses import asdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from omegaconf import OmegaConf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.g1.spec import JOINT_NAMES, TRACKED_BODY_NAMES
from paramimic.tracking.reference import ReferenceLibrary


class TrackingTests(unittest.TestCase):
    def test_future_goals_hold_the_last_frame_of_each_clip(self):
        body_count = len(TRACKED_BODY_NAMES)
        positions = torch.zeros(5, body_count, 3)
        rotations = torch.zeros(5, body_count, 4)
        rotations[..., 0] = 1
        joint_positions = torch.arange(5.0)[:, None].expand(-1, 29)
        library = ReferenceLibrary(
            dict(
                body_pos_w=positions,
                body_quat_w=rotations,
                body_lin_vel_w=positions,
                body_ang_vel_w=positions,
                joint_pos=joint_positions,
                joint_vel=torch.zeros_like(joint_positions),
            ),
            torch.tensor([3, 5]),
            list(TRACKED_BODY_NAMES),
            torch.zeros(29),
        )
        goals = library.goal_window(torch.tensor([1, 3]), 3).reshape(2, 3, 68)
        torch.testing.assert_close(
            goals[..., 0], torch.tensor([[1.0, 2.0, 2.0], [3.0, 4.0, 4.0]])
        )

    def test_exported_actor_matches_training_actor(self):
        from paramimic.tracking.export import export
        from paramimic.tracking.supermimic.policy.nets import Policy, PolicyCfg

        policy_cfg = PolicyCfg(encoder_hidden=(16,), decoder_hidden=(16,), goal_dim=689)
        policy = Policy(policy_cfg).eval()
        observations = torch.ones(2, 930)
        goals = torch.ones(2, 689)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            checkpoint = root / "checkpoint.pt"
            torch.save(
                dict(
                    policy=policy.state_dict(),
                    policy_cfg=asdict(policy_cfg),
                    joint_names=list(JOINT_NAMES),
                    physics_timestep=0.005,
                ),
                checkpoint,
            )
            output = export(
                OmegaConf.create(
                    dict(checkpoint=str(checkpoint), output=str(root / "actor"))
                )
            )
            actor = torch.jit.load(str(output / "policy.pt"))
            with torch.inference_mode():
                torch.testing.assert_close(
                    actor(observations, goals), policy(observations, goals)
                )


if __name__ == "__main__":
    unittest.main()
