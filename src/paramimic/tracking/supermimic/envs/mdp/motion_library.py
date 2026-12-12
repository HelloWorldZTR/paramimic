# Adapted from SuperMimic-Reproduced (https://github.com/CuboiLeo/SuperMimic-Reproduced, commit ba61053)
# Copyright (c) 2026 Yuxi Liu
# Licensed under the MIT License (see licenses/SuperMimic-Reproduced.txt).

"""G1 reference state, library protocol, and the 68 features used for each goal frame."""

from dataclasses import dataclass
from typing import Protocol

import torch

from paramimic.tracking.supermimic.kinematics.rotations import (
    projected_gravity,
    quat_apply_inverse,
    yaw_quat,
)


@dataclass
class RefState:
    root_pos_w: torch.Tensor  # (N,3)
    root_quat_w: torch.Tensor  # (N,4) wxyz
    joint_pos: torch.Tensor  # (N,29)
    root_lin_vel_w: torch.Tensor  # (N,3)
    root_ang_vel_w: torch.Tensor  # (N,3)
    joint_vel: torch.Tensor  # (N,29)


@dataclass
class RefBodies:
    pos_w: torch.Tensor  # (N,B,3)
    quat_w: torch.Tensor  # (N,B,4)
    lin_vel_w: torch.Tensor  # (N,B,3)
    ang_vel_w: torch.Tensor  # (N,B,3)


class MotionLibraryProtocol(Protocol):
    """Reference-library interface expected by SuperMimic world-model and policy trainers."""

    default_joint_pos: torch.Tensor

    def ref(self, frame: torch.Tensor) -> RefState: ...

    def bodies(self, frame: torch.Tensor) -> RefBodies: ...

    def last_frame_of(self, frame: torch.Tensor) -> torch.Tensor: ...

    def goal_window(
        self, frame: torch.Tensor, future_frames: int
    ) -> torch.Tensor: ...


def goal_features(ref: RefState, default_joint_pos: torch.Tensor) -> torch.Tensor:
    q = ref.root_quat_w
    grav = projected_gravity(q)
    ang_b = quat_apply_inverse(q, ref.root_ang_vel_w)
    lin_h = quat_apply_inverse(yaw_quat(q), ref.root_lin_vel_w)
    height = ref.root_pos_w[..., 2:3]
    return torch.cat(
        [ref.joint_pos - default_joint_pos, ref.joint_vel, grav, ang_b, lin_h, height],
        dim=-1,
    )
