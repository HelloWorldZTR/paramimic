"""SMPL-RIFKE forward kinematics, joint conventions, and command coordinate frames."""

import numpy as np
import torch
from torch import nn

from .rotations import (
    axis_angle_rotation,
    matrix_to_euler_angles,
    rotation_6d_to_matrix,
)

HUMAN_FPS = 20

PELVIS = 0
LEFT_HIP = 1
RIGHT_HIP = 2
SPINE1 = 3
LEFT_KNEE = 4
RIGHT_KNEE = 5
SPINE2 = 6
LEFT_ANKLE = 7
RIGHT_ANKLE = 8
SPINE3 = 9
LEFT_FOOT = 10
RIGHT_FOOT = 11
NECK = 12
LEFT_COLLAR = 13
RIGHT_COLLAR = 14
HEAD = 15
LEFT_SHOULDER = 16
RIGHT_SHOULDER = 17
LEFT_ELBOW = 18
RIGHT_ELBOW = 19
LEFT_WRIST = 20
RIGHT_WRIST = 21

SMPL_JOINT_NAMES = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)


def hip_frame(positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unit horizontal (forward, lateral) vectors from hip joints [..., joints, 3]."""
    lateral = positions[..., LEFT_HIP, :2] - positions[..., RIGHT_HIP, :2]
    lateral = lateral / lateral.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    forward = torch.stack((lateral[..., 1], -lateral[..., 0]), dim=-1)
    return forward, lateral


def align_initial_heading(positions: torch.Tensor) -> torch.Tensor:
    """Rotate [..., frames, joints, 3] around Z so frame-zero hip heading faces +X."""
    side = positions[..., 0, LEFT_HIP, :2] - positions[..., 0, RIGHT_HIP, :2]
    heading = torch.atan2(side[..., 1], side[..., 0]) - torch.pi / 2
    # Preserve the training implementation's floating-point order in backward.
    rotation = axis_angle_rotation("Z", -heading)
    return (rotation[..., None, None, :, :] @ positions[..., None]).squeeze(-1)


def initial_root_coordinates(positions: torch.Tensor, joint_index: int) -> torch.Tensor:
    """Express one joint relative to frame-zero pelvis and horizontal heading.

    Args:
        positions: Z-up FK joint positions [batch, frames, joints, 3], in meters.
        joint_index: Joint to express in the fixed reference frame.

    Returns:
        Coordinates [batch, frames, 3]. X is initial forward, Y initial left,
        and Z vertical displacement from the initial pelvis height.
    """
    origin = positions[:, :1, PELVIS]
    forward, lateral = hip_frame(positions[:, 0])
    relative = positions[:, :, joint_index] - origin
    return torch.stack(
        (
            (relative[..., :2] * forward[:, None]).sum(-1),
            (relative[..., :2] * lateral[:, None]).sum(-1),
            relative[..., 2],
        ),
        dim=-1,
    )


def fit_circle(root_xy: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a 2D circle (center, radius) to [batch, frames, 2] planar trajectory points."""
    origin = root_xy.mean(dim=1, keepdim=True)
    centered = root_xy - origin
    squared_distance = centered.square().sum(dim=-1)
    covariance = centered.transpose(1, 2) @ centered / root_xy.shape[1]
    target = (centered * squared_distance[..., None]).mean(dim=1) * 0.5
    scale = covariance.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    ridge = scale * 1e-6 + 1e-9
    identity = torch.eye(2, dtype=root_xy.dtype, device=root_xy.device)
    offset = torch.linalg.solve(covariance + ridge[:, None, None] * identity, target)
    radius = (
        (squared_distance.mean(dim=1) + offset.square().sum(dim=-1))
        .clamp_min(1e-12)
        .sqrt()
    )
    return origin[:, 0] + offset, radius


class Skeleton(nn.Module):
    """Differentiable FK for the corpus skeleton, independent of the trainer.

    The skeleton archive supplies rest joints, parents, and body height.
    Output joints are the 22 body joints plus two hand endpoints.
    """

    def __init__(self, path):
        super().__init__()
        with np.load(path, allow_pickle=False) as archive:
            self.register_buffer(
                "rest_positions", torch.tensor(archive["J"], dtype=torch.float32)
            )
            self.parents = archive["parents"][:22].tolist()
            self.height = float(archive["height"])

    def world_pose(self, motion):
        """Return Z-up world positions and global rotation matrices before alignment.

        Args:
            motion: SMPL-RIFKE features [batch, frames, 205], in meters/radians.

        Returns:
            Positions [batch, frames, 24, 3] and rotations [batch, frames, 22, 3, 3].
            Frame zero starts at the origin; subsequent frames integrate only
            preceding outgoing increments.
        """
        batch_size, frames, _ = motion.shape
        rotations = rotation_6d_to_matrix(
            motion[..., 4:136].reshape(batch_size, frames, 22, 6)
        )
        angles = matrix_to_euler_angles(rotations[:, :, 0], "ZYX")
        # Root channels encode outgoing increments: frame t integrates only frames before t.
        yaw = torch.cat(
            [torch.zeros_like(motion[:, :1, 3]), motion[:, :-1, 3].cumsum(1)], 1
        )
        yaw_rotation = axis_angle_rotation("Z", yaw)
        root_rotation = (
            yaw_rotation
            @ axis_angle_rotation("Y", angles[..., 1])
            @ axis_angle_rotation("X", angles[..., 2])
        )
        rotations = torch.cat([root_rotation[:, :, None], rotations[:, :, 1:]], 2)
        velocity = (yaw_rotation[..., :2, :2] @ motion[..., 1:3, None]).squeeze(-1)
        root_xy = torch.cat(
            [torch.zeros_like(velocity[:, :1]), velocity[:, :-1].cumsum(1)], 1
        )
        return self.forward_kinematics(
            rotations, torch.cat([root_xy, motion[..., :1]], -1)
        )

    def forward_kinematics(self, rotations, root_position):
        """Compose 22 local rotations with the skeleton and place the root in meters."""
        positions = [root_position]
        global_rotations = [rotations[..., 0, :, :]]
        rest_positions = self.rest_positions.to(rotations)
        # Traverse parents before children to compose global rotations and rest-pose offsets.
        for joint_index in range(1, 22):
            parent = self.parents[joint_index]
            global_rotations.append(
                global_rotations[parent] @ rotations[..., joint_index, :, :]
            )
            offset = rest_positions[joint_index] - rest_positions[parent]
            positions.append(
                positions[parent]
                + (global_rotations[parent] @ offset[:, None]).squeeze(-1)
            )
        # The motion stores 22 rotations; two rest-pose hand endpoints extend output to 24 joints.
        for joint_index, parent in [(22, LEFT_WRIST), (37, RIGHT_WRIST)]:
            offset = rest_positions[joint_index] - rest_positions[parent]
            positions.append(
                positions[parent]
                + (global_rotations[parent] @ offset[:, None]).squeeze(-1)
            )
        positions = torch.stack(positions, -2)
        return positions, torch.stack(global_rotations, -3)

    def forward(self, motion):
        """Return canonical joints [batch, frames, 24, 3] with initial heading +X."""
        positions, _ = self.world_pose(motion)
        return align_initial_heading(positions)
