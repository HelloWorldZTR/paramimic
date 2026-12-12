"""Clip-local reference library exposing goal windows for SuperMimic training and inference."""

import torch

from paramimic.g1 import TRACKED_BODY_NAMES

from .supermimic.envs.mdp.motion_library import RefBodies, RefState, goal_features


class ReferenceLibrary:
    """Expose the same clamped goal windows to collection, imagination and inference."""

    def __init__(self, arrays, ends, body_names, default_joint_pos):
        self.arrays = arrays
        self.ends = ends
        self.device = ends.device
        self.root_index = body_names.index("pelvis")
        self.body_indices = [body_names.index(name) for name in TRACKED_BODY_NAMES]
        self.default_joint_pos = default_joint_pos

    def ref(self, frames):
        root = self.root_index
        return RefState(
            self.arrays["body_pos_w"][frames, root],
            self.arrays["body_quat_w"][frames, root],
            self.arrays["joint_pos"][frames],
            self.arrays["body_lin_vel_w"][frames, root],
            self.arrays["body_ang_vel_w"][frames, root],
            self.arrays["joint_vel"][frames],
        )

    def bodies(self, frames):
        indices = self.body_indices
        return RefBodies(
            *(
                self.arrays[name][frames][..., indices, :]
                for name in (
                    "body_pos_w",
                    "body_quat_w",
                    "body_lin_vel_w",
                    "body_ang_vel_w",
                )
            )
        )

    def last_frame_of(self, frames):
        return self.ends[torch.bucketize(frames, self.ends, right=True)] - 1

    def goal_window(self, frames, count):
        indices = torch.minimum(
            frames[:, None] + torch.arange(count, device=self.device)[None],
            self.last_frame_of(frames)[:, None],
        )
        return goal_features(self.ref(indices), self.default_joint_pos).flatten(1)
