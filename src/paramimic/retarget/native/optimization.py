"""The projected sparse Gauss-Newton search used by the native PA pipeline."""

import numpy as np
import torch

from paramimic.g1 import aligned_human_positions

from .geometry import NativeGeometry


class NativeObjective:
    """Compute objective gradients with FK pullbacks and keep command curvature low rank."""

    def __init__(self, geometry, reference, task, command, scale, frames, pa, ground):
        self.geometry = geometry
        self.pa = pa
        self.margin = ground.margin_m
        self.reference = reference
        self.task = task
        self.frames = frames
        self.target = torch.tensor(command, dtype=torch.float64)
        self.spans = torch.tensor(
            [upper - lower for lower, upper in task.bounds], dtype=torch.float64
        )
        self.scale = scale
        self.states = reference.qpos.copy()
        self.baseline_joints = self.states[:, 7:].copy()
        baseline_points = geometry.evaluate(self.states)
        self.baseline_soles = baseline_points[:, 24:].copy()
        self.contact = np.ascontiguousarray(
            self.baseline_soles[..., 2] - geometry.radii < pa.contact_threshold_m,
            dtype=np.float64,
        )
        self.temporal = (
            (2, pa.acceleration_weight, pa.acceleration_scale_rad_s2),
            (3, pa.jerk_weight, pa.jerk_scale_rad_s3),
        )

    def evaluate(self, flattened, *, need_curvature=False):
        self.states[:, 7:] = flattened.reshape(self.baseline_joints.shape)
        points = self.geometry.evaluate(self.states)
        joints = self.states[:, 7:]
        pose_delta = joints - self.baseline_joints
        loss = self.pa.pose_weight * np.square(pose_delta).mean()
        gradient = pose_delta * (2 * self.pa.pose_weight / pose_delta.size)
        point_gradient = np.zeros_like(points)
        if self.contact.size:
            contact_delta = (points[:, 24:] - self.baseline_soles) * self.contact[
                ..., None
            ]
            loss += self.pa.contact_weight * np.square(contact_delta).mean()
            point_gradient[:, 24:] = contact_delta * (
                2 * self.pa.contact_weight / contact_delta.size
            )
            penetration = np.maximum(
                self.margin - (points[:, 24:, 2] - self.geometry.radii), 0
            )
            loss += self.pa.ground_weight * np.square(penetration).mean()
            point_gradient[:, 24:, 2] -= penetration * (
                2 * self.pa.ground_weight / penetration.size
            )

        world_points = torch.tensor(points, requires_grad=True)
        aligned = aligned_human_positions(
            world_points, self.reference.fps, self.scale, self.frames
        )
        measured = self.task.measure_positions(aligned[None]).reshape(-1)
        command_loss = (
            self.pa.command_weight
            * ((measured - self.target) / self.spans).square().mean()
        )
        command_jacobians = None
        if need_curvature:
            command_derivatives = []
            for axis in range(len(measured)):
                world_derivative = torch.autograd.grad(
                    measured[axis] / self.spans[axis],
                    world_points,
                    retain_graph=True,
                )[0].numpy()
                command_derivatives.append(
                    self.geometry.pullback(world_derivative).ravel()
                )
            command_jacobians = np.ascontiguousarray(command_derivatives) * np.sqrt(
                2 * self.pa.command_weight / len(measured)
            )
        command_loss.backward()
        loss += float(command_loss.detach())
        point_gradient += world_points.grad.numpy()

        for order, weight, scale in self.temporal:
            if len(joints) <= order:
                continue
            clock = self.reference.fps**order
            normalized = np.diff(joints, n=order, axis=0) * clock / scale
            loss += weight * np.square(normalized).mean()
            derivative = normalized * (2 * weight / normalized.size) / scale * clock
            for _ in range(order):
                extended = np.zeros((len(derivative) + 1, joints.shape[1]))
                extended[:-1] -= derivative
                extended[1:] += derivative
                derivative = extended
            gradient += derivative

        gradient += self.geometry.pullback(point_gradient)
        return float(loss), gradient.ravel(), command_jacobians

    def curvatures(self):
        frames, joints = self.baseline_joints.shape
        temporal = [
            2
            * weight
            / ((frames - order) * joints)
            * (self.reference.fps**order / scale) ** 2
            if frames > order
            else 0.0
            for order, weight, scale in self.temporal
        ]
        return (
            2 * self.pa.pose_weight / self.baseline_joints.size,
            2 * self.pa.contact_weight / (self.contact.size * 3)
            if self.contact.size
            else 0.0,
            2 * self.pa.ground_weight / self.contact.size if self.contact.size else 0.0,
            *temporal,
        )


def minimize_native(
    reference,
    geometry,
    endpoints,
    task,
    command,
    scale,
    frames,
    pa,
    ground,
    lower,
    upper,
):
    """Search the exact objective with a bounded sparse direction and Armijo backtracking."""
    native = NativeGeometry(geometry, endpoints, pa.native)
    objective = NativeObjective(
        native, reference, task, command, scale, frames, pa, ground
    )
    curvatures = objective.curvatures()
    lower, upper = lower.ravel(), upper.ravel()
    position = np.clip(reference.qpos[:, 7:].ravel(), lower, upper)
    damping = curvatures[0]
    for _ in range(pa.iterations):
        value, gradient, command_jacobians = objective.evaluate(
            position, need_curvature=True
        )
        projected_gradient = position - np.clip(position - gradient, lower, upper)
        if np.max(np.abs(projected_gradient)) <= pa.native.gtol:
            break
        active = np.ascontiguousarray(
            (lower == upper)
            | ((position <= lower + 1e-12) & (gradient > 0))
            | ((position >= upper - 1e-12) & (gradient < 0)),
            dtype=np.uint8,
        )
        direction = native.solve_direction(
            gradient,
            command_jacobians,
            active,
            objective.contact,
            curvatures,
            damping,
            ground.margin_m,
        )
        for line_search in range(pa.native.max_line_search_steps):
            candidate = np.clip(position + direction * 0.5**line_search, lower, upper)
            directional_derivative = gradient @ (candidate - position)
            if directional_derivative >= 0:
                continue
            candidate_value, _, _ = objective.evaluate(candidate)
            if candidate_value <= value + 1e-4 * directional_derivative:
                break
        else:
            damping *= 10
            if damping > 1e10:
                break
            continue
        position = candidate
        damping = (
            max(curvatures[0] * 1e-4, damping * 0.3)
            if line_search == 0
            else damping * 2
        )
        if value - candidate_value <= pa.native.ftol * max(
            1, abs(value), abs(candidate_value)
        ):
            break
    return position
