# Functions axis_angle_rotation, matrix_to_euler_angles, and rotation_6d_to_matrix
# are excerpted from PyTorch3D (https://github.com/facebookresearch/pytorch3d)
# Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
# Licensed under the BSD 3-Clause License (see licenses/PyTorch3D.txt).

"""Rotation conversions used by forward kinematics and AMASS encoding."""

import torch
import torch.nn.functional as functional


def axis_angle_rotation(axis: str, angle):
    """Return rotation matrices of shape (..., 3, 3) around axis "X", "Y", or "Z"."""
    cos = torch.cos(angle)
    sin = torch.sin(angle)
    one = torch.ones_like(angle)
    zero = torch.zeros_like(angle)

    if axis == "X":
        entries = (one, zero, zero, zero, cos, -sin, zero, sin, cos)
    elif axis == "Y":
        entries = (cos, zero, sin, zero, one, zero, -sin, zero, cos)
    else:
        entries = (cos, -sin, zero, sin, cos, zero, zero, zero, one)

    return torch.stack(entries, -1).reshape(angle.shape + (3, 3))


def _angle_from_tan(
    axis: str, other_axis: str, data, horizontal: bool, tait_bryan: bool
):
    middle_axis, last_axis = {"X": (2, 1), "Y": (0, 2), "Z": (1, 0)}[axis]
    if horizontal:
        last_axis, middle_axis = middle_axis, last_axis
    even = (axis + other_axis) in ["XY", "YZ", "ZX"]
    if horizontal == even:
        return torch.atan2(data[..., middle_axis], data[..., last_axis])
    if tait_bryan:
        return torch.atan2(-data[..., last_axis], data[..., middle_axis])
    return torch.atan2(data[..., last_axis], -data[..., middle_axis])


def _index_from_letter(letter: str):
    return {"X": 0, "Y": 1, "Z": 2}[letter]


def matrix_to_euler_angles(matrix, convention: str):
    """Convert rotation matrices (..., 3, 3) to Euler angles in radians."""
    first_axis = _index_from_letter(convention[0])
    last_axis = _index_from_letter(convention[2])
    tait_bryan = first_axis != last_axis
    if tait_bryan:
        central_angle = torch.asin(
            matrix[..., first_axis, last_axis]
            * (-1.0 if first_axis - last_axis in [-1, 2] else 1.0)
        )
    else:
        central_angle = torch.acos(matrix[..., first_axis, first_axis])

    angles = (
        _angle_from_tan(
            convention[0], convention[1], matrix[..., last_axis], False, tait_bryan
        ),
        central_angle,
        _angle_from_tan(
            convention[2], convention[1], matrix[..., first_axis, :], True, tait_bryan
        ),
    )
    return torch.stack(angles, -1)


def rotation_6d_to_matrix(rotation_features: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representations (*, 6) to rotation matrices (*, 3, 3)."""
    first_vector, second_vector = rotation_features[..., :3], rotation_features[..., 3:]
    first_unit = functional.normalize(first_vector, dim=-1)
    second_unit = (
        second_vector - (first_unit * second_vector).sum(-1, keepdim=True) * first_unit
    )
    second_unit = functional.normalize(second_unit, dim=-1)
    third_unit = torch.cross(first_unit, second_unit, dim=-1)
    return torch.stack((first_unit, second_unit, third_unit), dim=-2)


def axis_angle_matrices(poses: torch.Tensor) -> torch.Tensor:
    """Convert SMPL axis-angle vectors (..., 3) in radians to rotation matrices (..., 3, 3)."""
    angles = poses.norm(dim=-1, keepdim=True)
    half_angles = angles * 0.5
    sine_ratio = torch.where(
        angles < 1e-6,
        0.5 - angles.square() / 48,
        half_angles.sin() / angles,
    )
    real, along_x, along_y, along_z = torch.cat(
        (half_angles.cos(), poses * sine_ratio), dim=-1
    ).unbind(-1)
    factor = 2 / (
        real.square() + along_x.square() + along_y.square() + along_z.square()
    )
    return torch.stack(
        (
            1 - factor * (along_y.square() + along_z.square()),
            factor * (along_x * along_y - real * along_z),
            factor * (along_x * along_z + real * along_y),
            factor * (along_x * along_y + real * along_z),
            1 - factor * (along_x.square() + along_z.square()),
            factor * (along_y * along_z - real * along_x),
            factor * (along_x * along_z - real * along_y),
            factor * (along_y * along_z + real * along_x),
            1 - factor * (along_x.square() + along_y.square()),
        ),
        dim=-1,
    ).unflatten(-1, (3, 3))
