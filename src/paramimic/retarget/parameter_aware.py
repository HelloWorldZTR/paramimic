"""Refine a G1 reference with the achieved-command loss and trajectory regularizers."""

import mujoco
import numpy as np
from scipy.optimize import minimize
import torch

from paramimic.g1 import RobotReference, aligned_human_positions


def refine_parameters(
    reference, geometry, endpoints, task, command, scale, frames, pa, ground
):
    """Refine a trajectory with the Hydra-selected bounded search method."""
    baseline = reference.qpos
    lower = np.maximum(
        baseline[:, 7:] - pa.maximum_joint_change_rad, geometry.limits[:, 0]
    )
    upper = np.minimum(
        baseline[:, 7:] + pa.maximum_joint_change_rad, geometry.limits[:, 1]
    )
    lower[0] = upper[0] = baseline[0, 7:]

    if pa.optimizer == "gauss_newton":
        from .native.optimization import minimize_native

        optimized = minimize_native(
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
        )
    elif pa.optimizer == "lbfgsb":
        optimized = minimize_lbfgsb(
            baseline,
            reference.fps,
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
        )
    else:
        raise ValueError(f"Unknown parameter-aware optimizer: {pa.optimizer}")
    refined = baseline.copy()
    refined[:, 7:] = optimized.reshape(refined[:, 7:].shape)
    return RobotReference(refined, reference.fps)


def minimize_lbfgsb(
    baseline,
    fps,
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
    """Refine joint angles using bounded L-BFGS-B over the PyTorch objective."""
    data = mujoco.MjData(geometry.model)
    baseline_joints = torch.tensor(baseline[:, 7:], dtype=torch.float64)
    baseline_points, _ = geometry.forward_points(baseline, endpoints, data=data)
    baseline_soles = torch.tensor(baseline_points[:, 24:], dtype=torch.float64)
    radii = torch.tensor(
        [radius for _, _, radius in endpoints], dtype=torch.float64
    )
    contact = (baseline_soles[..., 2] - radii < pa.contact_threshold_m)[..., None]
    target = torch.tensor(command, dtype=torch.float64)
    spans = torch.tensor(
        [upper_bound - lower_bound for lower_bound, upper_bound in task.bounds],
        dtype=torch.float64,
    )

    def objective(flattened):
        states = baseline.copy()
        states[:, 7:] = flattened.reshape(-1, len(geometry.positions))
        points, jacobians = geometry.forward_points(
            states, endpoints, derivatives=True, data=data
        )
        world_points = torch.tensor(points, requires_grad=True)
        joints = torch.tensor(states[:, 7:], requires_grad=True)
        positions = aligned_human_positions(world_points, fps, scale, frames)
        measured = task.measure_positions(positions[None]).reshape(-1)
        loss = (
            pa.command_weight * ((measured - target) / spans).square().mean()
            + pa.pose_weight * (joints - baseline_joints).square().mean()
        )
        if endpoints:
            soles = world_points[:, 24:]
            heights = soles[..., 2] - radii
            loss = (
                loss
                + pa.contact_weight
                * ((soles - baseline_soles) * contact).square().mean()
                + pa.ground_weight
                * torch.relu(ground.margin_m - heights).square().mean()
            )
        acceleration = torch.diff(joints, n=2, dim=0) * fps**2
        jerk = torch.diff(joints, n=3, dim=0) * fps**3
        loss = (
            loss
            + pa.acceleration_weight
            * (acceleration / pa.acceleration_scale_rad_s2).square().mean()
            + pa.jerk_weight * (jerk / pa.jerk_scale_rad_s3).square().mean()
        )
        loss.backward()
        gradient = joints.grad.numpy()
        if world_points.grad is not None:
            gradient += np.einsum("fpd,fpdj->fj", world_points.grad.numpy(), jacobians)
        return float(loss.detach()), gradient.ravel()

    solution = minimize(
        objective,
        baseline[:, 7:].ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=list(zip(lower.ravel(), upper.ravel())),
        options={"maxiter": pa.iterations, "ftol": 1e-10, "maxls": 15},
    )
    if not np.isfinite(solution.fun) or not np.isfinite(solution.x).all():
        raise RuntimeError(
            f"Parameter refinement produced a nonfinite solution: {solution.message}"
        )
    return solution.x
