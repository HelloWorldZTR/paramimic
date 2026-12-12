# Adapted from GMR (https://github.com/YanjieZe/GMR, commit 25f56db)
# Copyright (c) 2025 Yanjieze
# Licensed under the MIT License (see licenses/GMR.txt).
# Modifications for ParaMimic: accept explicit robot XML and IK config paths,
# remove unused multi-robot path tables and rich stdout logging, and integrate
# SMPL-to-G1 grounding passes.

"""SMPL-to-G1 General Motion Retargeting (GMR) solver and grounding driver."""

import json
from pathlib import Path

import mink
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from paramimic.g1 import RobotReference
from paramimic.g1.geometry import G1Geometry
from paramimic.geometry.skeleton import HUMAN_FPS, SMPL_JOINT_NAMES

from .ground import SoleGroundLimit, constraints, project_pose

DEFAULT_G1_IK_CONFIG = Path(__file__).parent / "ik_configs" / "smplx_to_g1.json"


class GeneralMotionRetargeting:
    """General Motion Retargeting (GMR) IK solver for humanoid robots."""

    def __init__(
        self,
        robot_xml: str | Path,
        ik_config_path: str | Path = DEFAULT_G1_IK_CONFIG,
        human_scale: float | None = None,
        actual_human_height: float | None = None,
        solver: str = "daqp",
        damping: float = 5e-1,
        use_velocity_limit: bool = False,
    ) -> None:
        self.xml_file = str(Path(robot_xml).expanduser().resolve())
        self.model = mujoco.MjModel.from_xml_path(self.xml_file)

        self.robot_dof_names = {}
        for dof_index in range(self.model.nv):
            dof_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_JOINT, self.model.dof_jntid[dof_index]
            )
            self.robot_dof_names[dof_name] = dof_index

        self.robot_body_names = {}
        for body_index in range(self.model.nbody):
            body_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_BODY, body_index
            )
            self.robot_body_names[body_name] = body_index

        self.robot_motor_names = {}
        for motor_index in range(self.model.nu):
            motor_name = mujoco.mj_id2name(
                self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, motor_index
            )
            self.robot_motor_names[motor_name] = motor_index

        with open(ik_config_path) as config_stream:
            ik_config = json.load(config_stream)

        if human_scale is not None:
            self.human_scale_table = {
                body_name: human_scale
                for body_name in ik_config["human_scale_table"].keys()
            }
        else:
            ratio = (
                actual_human_height / ik_config["human_height_assumption"]
                if actual_human_height is not None
                else 1.0
            )
            self.human_scale_table = {
                body_name: value * ratio
                for body_name, value in ik_config["human_scale_table"].items()
            }

        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])

        self.max_iter = 10
        self.solver = solver
        self.damping = damping

        self.human_body_to_task1 = {}
        self.human_body_to_task2 = {}
        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}

        self.task_errors1 = {}
        self.task_errors2 = {}

        self.ik_limits = [mink.ConfigurationLimit(self.model)]
        if use_velocity_limit:
            velocity_limits = {
                motor_name: 3 * np.pi for motor_name in self.robot_motor_names.keys()
            }
            self.ik_limits.append(mink.VelocityLimit(self.model, velocity_limits))

        self.setup_retarget_configuration()
        self.ground_offset = 0.0

    def setup_retarget_configuration(self) -> None:
        self.configuration = mink.Configuration(self.model)

        self.tasks1 = []
        self.tasks2 = []

        for frame_name, entry in self.ik_match_table1.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task1[body_name] = task
                self.pos_offsets1[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets1[body_name] = Rotation.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks1.append(task)
                self.task_errors1[task] = []

        for frame_name, entry in self.ik_match_table2.items():
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = entry
            if pos_weight != 0 or rot_weight != 0:
                task = mink.FrameTask(
                    frame_name=frame_name,
                    frame_type="body",
                    position_cost=pos_weight,
                    orientation_cost=rot_weight,
                    lm_damping=1,
                )
                self.human_body_to_task2[body_name] = task
                self.pos_offsets2[body_name] = np.array(pos_offset) - self.ground
                self.rot_offsets2[body_name] = Rotation.from_quat(
                    rot_offset, scalar_first=True
                )
                self.tasks2.append(task)
                self.task_errors2[task] = []

    def update_targets(self, human_data, offset_to_ground: bool = False) -> None:
        human_data = self.to_numpy(human_data)
        human_data = self.scale_human_data(
            human_data, self.human_root_name, self.human_scale_table
        )
        human_data = self.offset_human_data(
            human_data, self.pos_offsets1, self.rot_offsets1
        )
        human_data = self.apply_ground_offset(human_data)
        if offset_to_ground:
            human_data = self.offset_human_data_to_ground(human_data)
        self.scaled_human_data = human_data

        if self.use_ik_match_table1:
            for body_name, task in self.human_body_to_task1.items():
                pos, rot = human_data[body_name]
                task.set_target(
                    mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos)
                )

        if self.use_ik_match_table2:
            for body_name, task in self.human_body_to_task2.items():
                pos, rot = human_data[body_name]
                task.set_target(
                    mink.SE3.from_rotation_and_translation(mink.SO3(rot), pos)
                )

    def retarget(self, human_data, offset_to_ground: bool = False) -> np.ndarray:
        self.update_targets(human_data, offset_to_ground)

        if self.use_ik_match_table1:
            curr_error = self.error1()
            dt = self.configuration.model.opt.timestep
            vel1 = mink.solve_ik(
                self.configuration,
                self.tasks1,
                dt,
                self.solver,
                self.damping,
                limits=self.ik_limits,
            )
            self.configuration.integrate_inplace(vel1, dt)
            next_error = self.error1()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                dt = self.configuration.model.opt.timestep
                vel1 = mink.solve_ik(
                    self.configuration,
                    self.tasks1,
                    dt,
                    self.solver,
                    self.damping,
                    limits=self.ik_limits,
                )
                self.configuration.integrate_inplace(vel1, dt)
                next_error = self.error1()
                num_iter += 1

        if self.use_ik_match_table2:
            curr_error = self.error2()
            dt = self.configuration.model.opt.timestep
            vel2 = mink.solve_ik(
                self.configuration,
                self.tasks2,
                dt,
                self.solver,
                self.damping,
                limits=self.ik_limits,
            )
            self.configuration.integrate_inplace(vel2, dt)
            next_error = self.error2()
            num_iter = 0
            while curr_error - next_error > 0.001 and num_iter < self.max_iter:
                curr_error = next_error
                dt = self.configuration.model.opt.timestep
                vel2 = mink.solve_ik(
                    self.configuration,
                    self.tasks2,
                    dt,
                    self.solver,
                    self.damping,
                    limits=self.ik_limits,
                )
                self.configuration.integrate_inplace(vel2, dt)
                next_error = self.error2()
                num_iter += 1

        return self.configuration.data.qpos.copy()

    def error1(self) -> float:
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks1]
            )
        )

    def error2(self) -> float:
        return np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.configuration) for task in self.tasks2]
            )
        )

    def to_numpy(self, human_data):
        for body_name in human_data.keys():
            human_data[body_name] = [
                np.asarray(human_data[body_name][0]),
                np.asarray(human_data[body_name][1]),
            ]
        return human_data

    def scale_human_data(self, human_data, human_root_name, human_scale_table):
        human_data_local = {}
        root_pos, root_quat = human_data[human_root_name]
        scaled_root_pos = human_scale_table[human_root_name] * root_pos

        for body_name in human_data.keys():
            if body_name not in human_scale_table or body_name == human_root_name:
                continue
            human_data_local[body_name] = (
                human_data[body_name][0] - root_pos
            ) * human_scale_table[body_name]

        human_data_global = {human_root_name: (scaled_root_pos, root_quat)}
        for body_name in human_data_local.keys():
            human_data_global[body_name] = (
                human_data_local[body_name] + scaled_root_pos,
                human_data[body_name][1],
            )
        return human_data_global

    def offset_human_data(self, human_data, pos_offsets, rot_offsets):
        """Apply local frame rotation and position offsets to each target body."""
        offset_data = {}
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_data[body_name] = [pos, quat]
            updated_quat = (
                Rotation.from_quat(quat, scalar_first=True) * rot_offsets[body_name]
            ).as_quat(scalar_first=True)
            offset_data[body_name][1] = updated_quat
            global_pos_offset = Rotation.from_quat(
                updated_quat, scalar_first=True
            ).apply(pos_offsets[body_name])
            offset_data[body_name][0] = pos + global_pos_offset
        return offset_data

    def offset_human_data_to_ground(self, human_data):
        """Shift all target bodies vertically so the lowest foot sits at 0.1 m."""
        offset_data = {}
        ground_offset = 0.1
        lowest_pos = np.inf

        for body_name in human_data.keys():
            if "Foot" not in body_name and "foot" not in body_name:
                continue
            pos, _ = human_data[body_name]
            if pos[2] < lowest_pos:
                lowest_pos = pos[2]
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_data[body_name] = [
                pos - np.array([0, 0, lowest_pos]) + np.array([0, 0, ground_offset]),
                quat,
            ]
        return offset_data

    def set_ground_offset(self, ground_offset: float) -> None:
        self.ground_offset = ground_offset

    def apply_ground_offset(self, human_data):
        for body_name in human_data.keys():
            pos, _ = human_data[body_name]
            human_data[body_name][0] = pos - np.array([0, 0, self.ground_offset])
        return human_data


def gmr_reference(motion, skeleton, xml, scale, ground, collision=None, endpoints=()):
    """Solve 20 Hz G1 poses, optionally enforcing tracker sole constraints in the IK."""
    with torch.no_grad():
        positions, rotations = skeleton.world_pose(torch.as_tensor(motion)[None])
    positions = positions[0, :, :22].numpy()
    quaternions = Rotation.from_matrix(
        rotations[0].numpy().reshape(-1, 3, 3)
    ).as_quat(scalar_first=True)
    quaternions = quaternions.reshape(len(motion), 22, 4)

    def targets(frame):
        return {
            name: (positions[frame, joint].copy(), quaternions[frame, joint].copy())
            for joint, name in enumerate(SMPL_JOINT_NAMES)
        }

    solver = GeneralMotionRetargeting(xml, human_scale=scale)
    native = G1Geometry(solver.model)
    offset = 0.0
    if ground.enabled:
        first = solver.retarget(targets(0), offset_to_ground=False)
        data = mujoco.MjData(solver.model)
        data.qpos[:] = first
        offset = native.lowest_foot_height(data)
        native_endpoints = native.map_sole_endpoints(collision, data, endpoints)
        # Start the constrained pass from a fresh IK state, matching the GMR baseline.
        solver = GeneralMotionRetargeting(xml, human_scale=scale)
        native = G1Geometry(solver.model)
        solver.ik_limits.append(
            SoleGroundLimit(native, native_endpoints, offset, ground.margin_m)
        )

    states = []
    for frame in range(len(motion)):
        attempts = ground.ik_attempts if ground.enabled else 1
        for _ in range(attempts):
            state = solver.retarget(targets(frame), offset_to_ground=False)
            if not ground.enabled:
                break
            _, heights = constraints(
                native, solver.configuration.data, native_endpoints, offset
            )
            if heights.min() >= -ground.ik_tolerance_m:
                break
        if ground.enabled and heights.min() < -ground.ik_tolerance_m:
            data = solver.configuration.data
            project_pose(
                native,
                data,
                native_endpoints,
                margin=ground.margin_m,
                offset=offset,
                iterations=ground.ik_projection_iterations,
                tolerance=ground.ik_projection_tolerance_m,
            )
            state = data.qpos.copy()
            solver.configuration.update(state)
        state = native.read(state)
        state[2] -= offset
        states.append(state)
    return RobotReference(np.asarray(states), HUMAN_FPS), native
