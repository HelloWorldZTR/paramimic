"""Sole-capsule inequalities and joint-limited nonlinear ground projection."""

import mujoco
import numpy as np
from mink.limits import Constraint, Limit
from qpsolvers import solve_qp

from paramimic.g1 import RobotReference


def constraints(geometry, data, endpoints, offset=0.0):
    """Evaluate sole heights and negative vertical Jacobians for QP inequalities."""
    rows, heights = [], []
    mujoco.mj_forward(geometry.model, data)
    for body, local_point, radius in endpoints:
        point = geometry.world_point(data, body, local_point)
        jacobian = geometry.point_jacobian(data, point, body)
        rows.append(-jacobian[2])
        heights.append(float(point[2] - radius - offset))
    return np.asarray(rows), np.asarray(heights)


def project_pose(
    geometry,
    data,
    endpoints,
    margin=0.001,
    offset=0.0,
    iterations=20,
    tolerance=2e-6,
):
    """Minimize correction with floating-base weight 100 and joint-step bound .05."""
    model = geometry.model
    weights = np.ones(model.nv)
    weights[:6] = 100.0
    for iteration in range(iterations + 1):
        rows, heights = constraints(geometry, data, endpoints, offset)
        lower = np.full(model.nv, -0.05)
        upper = np.full(model.nv, 0.05)
        for joint in range(model.njnt):
            if not model.jnt_limited[joint] or model.jnt_type[joint] not in (
                mujoco.mjtJoint.mjJNT_HINGE,
                mujoco.mjtJoint.mjJNT_SLIDE,
            ):
                continue
            address = model.jnt_dofadr[joint]
            position = data.qpos[model.jnt_qposadr[joint]]
            lower[address] = max(lower[address], model.jnt_range[joint, 0] - position)
            upper[address] = min(upper[address], model.jnt_range[joint, 1] - position)
        joints_feasible = bool(np.all(lower <= 1e-7) and np.all(upper >= -1e-7))
        if heights.min() >= margin - 1e-7 and joints_feasible:
            return float(heights.min())
        if iteration == iterations:
            if heights.min() >= margin - tolerance and joints_feasible:
                return float(heights.min())
            raise RuntimeError(f"Ground projection did not converge: {heights.min()}")
        delta = solve_qp(
            np.diag(weights),
            np.zeros(model.nv),
            rows,
            heights - margin,
            lb=lower,
            ub=upper,
            solver="daqp",
        )
        if delta is None or not np.isfinite(delta).all():
            raise RuntimeError("Ground projection QP is infeasible")
        mujoco.mj_integratePos(model, data.qpos, delta, 1.0)


class SoleGroundLimit(Limit):
    """Enforce the tracker sole clearance inside each GMR IK step."""

    def __init__(self, geometry, endpoints, offset, margin):
        self.geometry = geometry
        self.endpoints = endpoints
        self.offset = offset
        self.margin = margin

    def compute_qp_inequalities(self, configuration, dt):
        rows, heights = constraints(
            self.geometry, configuration.data, self.endpoints, self.offset
        )
        return Constraint(rows, heights - self.margin)


def project_reference(reference, geometry, endpoints, settings):
    """Reapply the ground inequalities after clock conversion or refinement."""
    data = mujoco.MjData(geometry.model)
    states = reference.qpos.copy()
    for frame, state in enumerate(reference.qpos):
        geometry.write(data, state)
        project_pose(
            geometry,
            data,
            endpoints,
            margin=settings.margin_m,
            iterations=settings.projection_iterations,
            tolerance=settings.tolerance_m,
        )
        states[frame] = geometry.read(data.qpos)
    return RobotReference(states, reference.fps)
