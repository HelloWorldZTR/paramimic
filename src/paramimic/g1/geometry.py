"""Unified MuJoCo G1 model builder, state mapping, FK, and foot geometry helpers."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .reference import RobotReference
from .spec import (
    ARMATURE,
    CONTROL_TIMESTEP,
    DERIVATIVE,
    EFFORT_LIMITS,
    FOOT_BODY_NAMES,
    HUMAN_JOINT_BODIES,
    JOINT_NAMES,
    PROPORTIONAL,
    control_substeps,
)


def robot_spec(xml: str):
    """Load a robot-only G1 XML, stripping existing actuators and keyframes."""
    specification = mujoco.MjSpec.from_file(str(Path(xml).expanduser().resolve()))
    for actuator in list(specification.actuators):
        specification.delete(actuator)
    for keyframe in list(specification.keys):
        specification.delete(keyframe)
    # A robot-only XML prevents duplicated terrain when mjlab attaches the entity.
    if any(
        geometry.type == mujoco.mjtGeom.mjGEOM_PLANE for geometry in specification.geoms
    ):
        raise ValueError(
            "robot.xml must contain the robot only, without a ground plane"
        )
    joints = [
        joint.name
        for joint in specification.joints
        if joint.type != mujoco.mjtJoint.mjJNT_FREE
    ]
    if set(joints) != set(JOINT_NAMES) or len(joints) != len(JOINT_NAMES):
        raise ValueError("Robot must contain exactly the 29 named G1 joints")
    return specification


def build_model(xml: str, timestep: float = 0.005):
    """Compile native MuJoCo with the same implicit position PD as mjlab."""
    control_substeps(timestep)
    specification = robot_spec(xml)
    specification.option.timestep = timestep
    specification.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    specification.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    specification.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    specification.option.impratio = 1.0
    specification.option.iterations = 10
    specification.option.ls_iterations = 20
    specification.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        friction=[1.0, 0.005, 0.0001],
    )
    for joint_index, name in enumerate(JOINT_NAMES):
        specification.joint(name).armature = float(ARMATURE[joint_index])
        specification.joint(name).frictionloss = 0.0
        effort = float(EFFORT_LIMITS[joint_index])
        specification.add_actuator(
            name=name + "_motor",
            target=name,
            trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED,
            gainprm=[float(PROPORTIONAL[joint_index]), 0, 0, 0, 0, 0, 0, 0, 0, 0],
            biastype=mujoco.mjtBias.mjBIAS_AFFINE,
            biasprm=[
                0,
                -float(PROPORTIONAL[joint_index]),
                -float(DERIVATIVE[joint_index]),
                0,
                0,
                0,
                0,
                0,
                0,
                0,
            ],
            ctrllimited=False,
            forcelimited=True,
            forcerange=[-effort, effort],
        )
    return specification.compile()


class G1Geometry:
    """Single MuJoCo adapter for Unitree G1 state packing, FK, and foot geometry."""

    def __init__(self, model, *, require_root_first: bool = False):
        self.model = model
        free_joints = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        valid_free = (
            free_joints.tolist() == [0] if require_root_first else len(free_joints) == 1
        )
        if model.nq != 36 or model.nv != 35 or not valid_free:
            raise ValueError("Expected a floating-base 29-joint G1 model")
        joints = [model.joint(name) for name in JOINT_NAMES]
        joint_ids = np.array([joint.id for joint in joints], dtype=np.int32)
        if not np.all(model.jnt_type[joint_ids] == mujoco.mjtJoint.mjJNT_HINGE):
            raise ValueError("Expected the 29 named G1 joints to be hinges")

        self.joint_ids = joint_ids
        self.root_address = int(model.jnt_qposadr[free_joints[0]])
        self.root_velocity = int(model.jnt_dofadr[free_joints[0]])
        self.root = slice(self.root_address, self.root_address + 7)
        self.positions = [int(joint.qposadr[0]) for joint in joints]
        self.velocities = [int(joint.dofadr[0]) for joint in joints]
        self.limits = np.asarray(
            [
                joint.range if joint.limited.item() else (-np.inf, np.inf)
                for joint in joints
            ]
        )
        self.pelvis = model.body("pelvis").id
        self.body_ids = list(range(1, model.nbody))
        self.body_names = [model.body(index).name for index in self.body_ids]
        self.joint_names = [
            model.joint(index).name
            for index in range(model.njnt)
            if model.jnt_type[index] != mujoco.mjtJoint.mjJNT_FREE
        ]
        self.human_body_ids = [model.body(name).id for name in HUMAN_JOINT_BODIES]
        self.foot_body_ids = [model.body(name).id for name in FOOT_BODY_NAMES]
        self.actuators = [
            int(matches[0])
            for joint in joints
            if len(matches := np.flatnonzero(model.actuator_trnid[:, 0] == joint.id)) == 1
        ]

    def read(self, qpos: np.ndarray) -> np.ndarray:
        """Pack native MuJoCo qpos into [root(7), named_joints(29)]."""
        return np.r_[qpos[self.root], qpos[self.positions]]

    def write(self, data, state: np.ndarray) -> None:
        """Unpack [root(7), named_joints(29)] into native MuJoCo data.qpos."""
        data.qpos[self.root] = state[:7]
        data.qpos[self.positions] = state[7:]

    def world_point(self, data, body: int, local_point: np.ndarray) -> np.ndarray:
        """Transform a body-local point to world coordinates."""
        return data.xpos[body] + data.xmat[body].reshape(3, 3) @ local_point

    def point_jacobian(self, data, point: np.ndarray, body: int) -> np.ndarray:
        """Compute the 3 x nv linear Jacobian for a world point attached to ``body``."""
        jacobian = np.zeros((3, self.model.nv))
        mujoco.mj_jac(self.model, data, jacobian, None, point, body)
        return jacobian

    def foot_collision_geoms(self) -> list[tuple[int, int]]:
        """Return (geom_id, body_id) for all active collision geoms on both soles."""
        model = self.model
        foot_set = set(self.foot_body_ids)
        return [
            (geometry, int(model.geom_bodyid[geometry]))
            for geometry in range(model.ngeom)
            if model.geom_bodyid[geometry] in foot_set
            and (model.geom_contype[geometry] or model.geom_conaffinity[geometry])
        ]

    def foot_geom_names(self) -> tuple[str, ...]:
        """Return named foot collision geometries required for friction randomization."""
        names = tuple(
            self.model.geom(geometry).name for geometry, _ in self.foot_collision_geoms()
        )
        if not names or not all(names):
            raise ValueError(
                "Training needs the G1 XML with named foot collision geometries"
            )
        return names

    def sole_endpoints(self) -> list[tuple[int, np.ndarray, float]]:
        """Extract capsule endpoints (body_id, local_point, radius) for both soles."""
        model = self.model
        endpoints = []
        for body in self.foot_body_ids:
            previous_count = len(endpoints)
            for geometry, geom_body in self.foot_collision_geoms():
                if geom_body != body:
                    continue
                if model.geom_type[geometry] != mujoco.mjtGeom.mjGEOM_CAPSULE:
                    raise ValueError("Ground constraints require tracker sole capsules")
                axis = Rotation.from_quat(model.geom_quat[geometry][[1, 2, 3, 0]]).apply(
                    [0, 0, model.geom_size[geometry, 1]]
                )
                for sign in (-1, 1):
                    endpoints.append(
                        (
                            body,
                            model.geom_pos[geometry] + sign * axis,
                            float(model.geom_size[geometry, 0]),
                        )
                    )
            if len(endpoints) == previous_count:
                raise ValueError(
                    f"No foot collision endpoints for {model.body(body).name}"
                )
        return endpoints

    def lowest_foot_height(self, data) -> float:
        """Compute the lowest world Z height across posed ankle collision geometries."""
        model = self.model
        mujoco.mj_forward(model, data)
        heights = []
        for geometry, _ in self.foot_collision_geoms():
            position = data.geom_xpos[geometry]
            rotation = data.geom_xmat[geometry].reshape(3, 3)
            size = model.geom_size[geometry]
            kind = model.geom_type[geometry]
            if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
                heights.append(position[2] - size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                heights.append(position[2] - abs(rotation[2, 2]) * size[1] - size[0])
            elif kind == mujoco.mjtGeom.mjGEOM_BOX:
                heights.append(position[2] - np.abs(rotation[2]) @ size)
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                mesh_id = model.geom_dataid[geometry]
                start = model.mesh_vertadr[mesh_id]
                vertices = model.mesh_vert[start : start + model.mesh_vertnum[mesh_id]]
                heights.append((vertices @ rotation.T + position)[:, 2].min())
        if not heights:
            raise ValueError("GMR XML has no supported ankle collision geometry")
        return float(min(heights))

    def map_sole_endpoints(
        self, other: "G1Geometry", data, endpoints: list[tuple[int, np.ndarray, float]]
    ) -> list[tuple[int, np.ndarray, float]]:
        """Transfer local sole capsule endpoints from ``other`` after checking ankle match."""
        other_data = mujoco.MjData(other.model)
        other.write(other_data, self.read(data.qpos))
        mujoco.mj_forward(other.model, other_data)
        mapped = []
        for body, local_point, radius in endpoints:
            native_body = self.model.body(other.model.body(body).name).id
            if not (
                np.allclose(
                    data.xpos[native_body], other_data.xpos[body], atol=1e-6, rtol=0
                )
                and np.allclose(
                    data.xmat[native_body], other_data.xmat[body], atol=1e-6, rtol=0
                )
            ):
                raise ValueError(
                    "GMR and collision XML must have matching ankle kinematics"
                )
            mapped.append((native_body, local_point, radius))
        return mapped

    def forward_points(
        self,
        states: np.ndarray,
        endpoints: list[tuple[int, np.ndarray, float]] | tuple = (),
        derivatives: bool = False,
        data=None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """Evaluate the 24 human-proxy body positions and optional sole endpoints.

        When ``derivatives=True``, also returns dense Jacobians over the 29 actuated joints.
        """
        model = self.model
        data = mujoco.MjData(model) if data is None else data
        point_bodies = self.human_body_ids + [body for body, _, _ in endpoints]
        points = np.empty((len(states), len(point_bodies), 3))
        jacobians = (
            np.empty((*points.shape, len(self.velocities))) if derivatives else None
        )
        for frame, state in enumerate(states):
            self.write(data, state)
            mujoco.mj_forward(model, data)
            points[frame, :24] = data.xpos[self.human_body_ids]
            for index, (body, local_point, _) in enumerate(endpoints, start=24):
                points[frame, index] = self.world_point(data, body, local_point)
            if derivatives:
                for index, body in enumerate(point_bodies):
                    jacobians[frame, index] = self.point_jacobian(
                        data, points[frame, index], body
                    )[:, self.velocities]
        return points, jacobians

    def reference_kinematics(
        self, reference: RobotReference
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Prepare native states, velocities and full-body FK for a single clip."""
        model = self.model
        states = np.tile(model.qpos0, (len(reference.qpos), 1))
        states[:, self.root] = reference.qpos[:, :7]
        states[:, self.positions] = reference.qpos[:, 7:]
        velocities = np.zeros((len(states), model.nv))
        for frame in range(len(states) - 1):
            mujoco.mj_differentiatePos(
                model,
                velocities[frame],
                CONTROL_TIMESTEP,
                states[frame],
                states[frame + 1],
            )
        velocities[-1] = velocities[-2]
        # The training references use central differences for actuated joints.
        velocities[:, 6:] = np.gradient(states[:, 7:], CONTROL_TIMESTEP, axis=0)

        body_ids = self.body_ids
        body_positions = np.empty((len(states), len(body_ids), 3), dtype=np.float32)
        body_rotations = np.empty((len(states), len(body_ids), 4), dtype=np.float32)
        body_velocities = np.empty((len(states), len(body_ids), 6), dtype=np.float32)
        data = mujoco.MjData(model)
        velocity = np.empty(6)
        for frame, (pose, speeds) in enumerate(zip(states, velocities)):
            data.qpos[:] = pose
            data.qvel[:] = speeds
            mujoco.mj_forward(model, data)
            body_positions[frame] = data.xpos[body_ids]
            body_rotations[frame] = data.xquat[body_ids]
            for body_index, body_id in enumerate(body_ids):
                mujoco.mj_objectVelocity(
                    model, data, mujoco.mjtObj.mjOBJ_XBODY, body_id, velocity, 0
                )
                body_velocities[frame, body_index] = velocity
        arrays = dict(
            joint_pos=states[:, 7:].astype(np.float32),
            joint_vel=velocities[:, 6:].astype(np.float32),
            body_pos_w=body_positions,
            body_quat_w=body_rotations,
            body_lin_vel_w=body_velocities[..., 3:],
            body_ang_vel_w=body_velocities[..., :3],
        )
        return states, velocities, arrays
