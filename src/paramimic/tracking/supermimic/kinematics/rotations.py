# Adapted from SuperMimic-Reproduced (https://github.com/CuboiLeo/SuperMimic-Reproduced, commit ba61053)
# Copyright (c) 2026 Yuxi Liu
# Licensed under the MIT License (see licenses/SuperMimic-Reproduced.txt).

"""Differentiable WXYZ quaternion operations for training and CPU inference."""

from __future__ import annotations

import math

import torch

_EPS = 1.0e-8


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(_EPS)


def quat_apply(quaternion, vector):
    imaginary = quaternion[..., 1:]
    cross_twice = 2 * torch.linalg.cross(imaginary, vector)
    return (
        vector
        + quaternion[..., :1] * cross_twice
        + torch.linalg.cross(imaginary, cross_twice)
    )


def quat_apply_inverse(quaternion, vector):
    imaginary = quaternion[..., 1:]
    cross_twice = 2 * torch.linalg.cross(imaginary, vector)
    return (
        vector
        - quaternion[..., :1] * cross_twice
        + torch.linalg.cross(imaginary, cross_twice)
    )


def quat_inv(quaternion):
    conjugate = torch.cat((quaternion[..., :1], -quaternion[..., 1:]), dim=-1)
    return conjugate / quaternion.square().sum(dim=-1, keepdim=True).clamp_min(1e-9)


def quat_mul(left, right):
    left_real, left_vector = left[..., :1], left[..., 1:]
    right_real, right_vector = right[..., :1], right[..., 1:]
    real = left_real * right_real - (left_vector * right_vector).sum(-1, keepdim=True)
    vector = (
        left_real * right_vector
        + right_real * left_vector
        + torch.linalg.cross(left_vector, right_vector)
    )
    return torch.cat((real, vector), dim=-1)


def quat_from_angle_axis(angle, axis):
    half_angle = angle[..., None] / 2
    unit_axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return quat_normalize(
        torch.cat((half_angle.cos(), unit_axis * half_angle.sin()), dim=-1)
    )


def matrix_from_quat(quaternion):
    unit = quat_normalize(quaternion)[..., None, :]
    axes = torch.eye(3, device=unit.device, dtype=unit.dtype).expand(
        *unit.shape[:-2], 3, 3
    )
    return quat_apply(unit.expand(*unit.shape[:-2], 3, 4), axes).transpose(-1, -2)


def quat_canonical(q: torch.Tensor) -> torch.Tensor:
    """Flip sign so that w >= 0 (removes the double cover ambiguity)."""
    return torch.where(q[..., :1] < 0, -q, q)


def quat_from_rotvec(v: torch.Tensor) -> torch.Tensor:
    """Exponential map: rotation vector (angle * axis) -> unit quaternion (wxyz).

    Uses a Taylor expansion of sin(a/2)/a near zero so gradients stay finite at v = 0.
    """
    angle_sq = (v * v).sum(-1, keepdim=True)
    angle = torch.sqrt(angle_sq.clamp_min(1e-30))
    half = 0.5 * angle
    small = angle < 1e-4
    # sin(half)/angle with series fallback: 1/2 - angle^2/48
    k = torch.where(small, 0.5 - angle_sq / 48.0, torch.sin(half) / angle)
    w = torch.where(small, 1.0 - angle_sq / 8.0, torch.cos(half))
    return torch.cat([w, v * k], dim=-1)


def rotvec_from_quat(q: torch.Tensor) -> torch.Tensor:
    """Logarithmic map: unit quaternion (wxyz) -> rotation vector in (-pi, pi]."""
    q = quat_canonical(q)
    w = q[..., :1]
    xyz = q[..., 1:]
    s = xyz.norm(dim=-1, keepdim=True)
    angle = 2.0 * torch.atan2(s, w)
    small = s < 1e-6
    # angle / sin(angle/2) == angle / s ; series: 2 + angle^2/12 ... (with s ~ angle/2)
    k = torch.where(
        small,
        2.0 + (angle * angle) / 12.0,
        angle / torch.where(small, torch.ones_like(s), s),
    )
    return xyz * k


def quat_integrate(q: torch.Tensor, dtheta_body: torch.Tensor) -> torch.Tensor:
    """Apply a body-frame rotation increment: q ⊗ exp(dtheta)."""
    return quat_normalize(quat_mul(q, quat_from_rotvec(dtheta_body)))


def rot6d_from_quat(q: torch.Tensor) -> torch.Tensor:
    """First two columns of the rotation matrix, flattened (..., 6)."""
    m = matrix_from_quat(q)
    return m[..., :, :2].reshape(*q.shape[:-1], 6)


def heading_yaw(q: torch.Tensor) -> torch.Tensor:
    """Yaw angle of the heading frame of q (rotation of the body x-axis about world z)."""
    w, x, y, z = q.unbind(-1)
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny_cosp, cosy_cosp)


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack([torch.cos(half), zeros, zeros, torch.sin(half)], dim=-1)


def heading_quat(q: torch.Tensor) -> torch.Tensor:
    """Unit quaternion of the pure-yaw heading frame (same as mjlab yaw_quat, but via atan2)."""
    return quat_from_yaw(heading_yaw(q))


def wrap_to_pi(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def projected_gravity(q_body_w: torch.Tensor) -> torch.Tensor:
    """Gravity direction (0,0,-1) expressed in the body frame."""
    g = torch.tensor([0.0, 0.0, -1.0], dtype=q_body_w.dtype, device=q_body_w.device)
    g = g.expand(*q_body_w.shape[:-1], 3)
    return quat_apply_inverse(q_body_w, g)


yaw_quat = heading_quat
