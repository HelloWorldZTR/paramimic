"""Convert full AMASS recordings to the 20 Hz SMPL-RIFKE feature timeline."""

import numpy as np
import torch
from torch.nn import functional

from paramimic.geometry.rotations import (
    axis_angle_matrices,
    axis_angle_rotation,
    matrix_to_euler_angles,
)
from paramimic.geometry.skeleton import HUMAN_FPS

MIRRORED_JOINTS = (
    0,
    2,
    1,
    3,
    5,
    4,
    6,
    8,
    7,
    9,
    11,
    10,
    12,
    14,
    13,
    15,
    17,
    16,
    19,
    18,
    21,
    20,
)


def interpolate_axis_angles(start, stop, fraction):
    """Spherical linear interpolation of axis-angle vectors on the AMASS timeline."""
    start_direction = start / start.norm(dim=-1, keepdim=True)
    stop_direction = stop / stop.norm(dim=-1, keepdim=True)
    direction_dot = (start_direction * stop_direction).sum(dim=-1, keepdim=True)
    magnitude = direction_dot.abs()
    use_linear = magnitude.isnan() | (magnitude > 0.9995)
    angle = torch.where(use_linear, 0.0, direction_dot).acos()
    partial_angle = fraction * angle
    sine = angle.sin()
    start_weight = (angle - partial_angle).sin() / sine
    stop_weight = partial_angle.sin() / sine
    spherical = start_weight * start + stop_weight * stop
    return torch.where(use_linear, torch.lerp(start, stop, fraction), spherical)


def encode_recording(path, skeleton, mirror=False):
    """Resample and encode the recording before cropping annotated frame intervals."""
    with np.load(path, allow_pickle=False) as archive:
        fps_key = (
            "mocap_framerate" if "mocap_framerate" in archive else "mocap_frame_rate"
        )
        source_fps = float(archive[fps_key])
        poses = torch.tensor(archive["poses"][:, :66], dtype=torch.float32)
        translation = torch.tensor(archive["trans"], dtype=torch.float32)
    poses = poses.reshape(-1, 22, 3)
    if mirror:
        # Reflect X and swap anatomical sides before applying FK.
        poses = poses[:, MIRRORED_JOINTS]
        poses[..., 1:] *= -1
        translation[:, 0] *= -1

    scale = HUMAN_FPS / source_fps
    source_frames = functional.interpolate(
        torch.arange(len(poses), dtype=torch.float32)[None, None],
        scale_factor=scale,
        mode="linear",
    )[0, 0]
    lower = source_frames.floor().long()
    upper = source_frames.ceil().long()
    fraction = (source_frames - lower)[:, None, None]
    poses = interpolate_axis_angles(poses[lower], poses[upper], fraction).double()
    translation = functional.interpolate(
        translation.T[None], scale_factor=scale, mode="linear"
    )[0].T.double()

    rotations = axis_angle_matrices(poses)
    joints, _ = skeleton.forward_kinematics(
        rotations, translation + skeleton.rest_positions[0]
    )
    root_height = joints[:, 0, 2] - joints[..., 2].min()
    local_joints = joints[:, 1:] - joints[:, :1]

    # Keep tilt in the root rotation and store outgoing yaw/XY increments separately.
    yaw, pitch, roll = matrix_to_euler_angles(rotations[:, 0], "ZYX").unbind(-1)
    heading = axis_angle_rotation("Z", yaw)
    heading_xy = heading[:, :2, :2]
    root_tilt = axis_angle_rotation("Y", pitch) @ axis_angle_rotation("X", roll)
    local_rotations = torch.cat((root_tilt[:, None], rotations[:, 1:]), dim=1)
    rotation_features = local_rotations[..., :2, :].flatten(1)

    displacement = joints[:, 0, :2].diff(dim=0)
    last_displacement = displacement[-1] + (displacement[-1] - displacement[-2])
    displacement = torch.cat((displacement, last_displacement[None]))
    local_displacement = torch.einsum("tij,ti->tj", heading_xy, displacement)

    heading_steps = heading[1:] @ heading[:-1].transpose(-1, -2)
    last_step = heading_steps[-1] @ (
        heading_steps[-1] @ heading_steps[-2].transpose(-1, -2)
    )
    heading_steps = torch.cat((heading_steps, last_step[None]))
    yaw_steps = torch.atan2(heading_steps[:, 1, 0], heading_steps[:, 0, 0])

    joints_xy = torch.einsum("tij,tki->tkj", heading_xy, local_joints[..., :2])
    joint_features = torch.cat((joints_xy, local_joints[..., 2:]), dim=-1).flatten(1)
    return (
        torch.cat(
            (
                root_height[:, None],
                local_displacement,
                yaw_steps[:, None],
                rotation_features,
                joint_features,
            ),
            dim=-1,
        )
        .float()
        .numpy()
    )
