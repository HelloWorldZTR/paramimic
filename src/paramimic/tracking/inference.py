"""Execute a named G1 reference in native MuJoCo using an exported TorchScript actor."""

import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from paramimic.g1 import (
    ACTION_SCALE,
    DEFAULT_POSITIONS,
    ENDPOINT_NAMES,
    JOINT_NAMES,
    REFERENCE_FPS,
    TRACKED_BODY_NAMES,
    control_substeps,
    load_reference,
    write_reference,
)
from paramimic.g1.geometry import G1Geometry, build_model

from .reference import ReferenceLibrary
from .supermimic.world_model.heads import (
    analytic_observation,
    anchor_relative_obs,
    flatten_history_term_major,
)


class Tracker:
    """CPU actor and MuJoCo simulator with shared G1 action calibration."""

    def __init__(self, config):
        thresholds = config.termination
        if (
            float(thresholds.anchor_height) <= 0
            or float(thresholds.projected_gravity) <= 0
            or float(thresholds.endpoint_height) <= 0
        ):
            raise ValueError("Termination thresholds must be positive")
        self.model = build_model(config.robot.xml, config.robot.timestep)
        self.geometry = G1Geometry(self.model, require_root_first=True)
        self.substeps = control_substeps(config.robot.timestep)
        metadata = {"robot.json": ""}
        self.actor = torch.jit.load(
            str(Path(config.actor).expanduser()),
            map_location="cpu",
            _extra_files=metadata,
        ).eval()
        robot = json.loads(metadata["robot.json"])
        if robot["joint_names"] != self.geometry.joint_names or not np.isclose(
            robot["physics_timestep"], config.robot.timestep
        ):
            raise ValueError(
                "Actor joint order or timestep differs from the supplied G1 XML"
            )
        self.to_native = [JOINT_NAMES.index(name) for name in robot["joint_names"]]
        self.to_named = [robot["joint_names"].index(name) for name in JOINT_NAMES]
        self.defaults = torch.tensor(
            DEFAULT_POSITIONS[self.to_native], dtype=torch.float32
        )
        self.thresholds = thresholds
        self.body_names = self.geometry.body_names
        self.tracked_indices = [
            self.body_names.index(name) for name in TRACKED_BODY_NAMES
        ]
        self.anchor_index = self.body_names.index("torso_link")
        self.endpoint_indices = [self.body_names.index(name) for name in ENDPOINT_NAMES]

    @torch.inference_mode()
    def rollout(self, reference):
        """Run N-1 controls for N reference states and retain any partial trajectory."""
        states, velocities, arrays = self.geometry.reference_kinematics(reference)
        library = ReferenceLibrary(
            {name: torch.from_numpy(values) for name, values in arrays.items()},
            torch.tensor([len(states)]),
            self.body_names,
            self.defaults,
        )
        frames = torch.arange(len(states) - 1)
        goals = library.goal_window(frames, 10)
        pelvis_positions = library.arrays["body_pos_w"][:, library.root_index]
        pelvis_rotations = library.arrays["body_quat_w"][:, library.root_index]
        target_body_positions = arrays["body_pos_w"]
        target_gravity = (
            Rotation.from_quat(reference.qpos[:, [4, 5, 6, 3]])
            .inv()
            .apply([0, 0, -1])[:, 2]
        )
        data = mujoco.MjData(self.model)
        data.qpos[:] = states[0]
        data.qvel[:] = velocities[0]
        mujoco.mj_forward(self.model, data)

        previous = torch.zeros(1, 29)
        context = torch.zeros(1, 33)
        history = None
        actions, achieved, positions, errors = [], [], [], []

        def record_state(frame):
            pose = self.geometry.read(data.qpos)
            achieved.append(pose)
            positions.append(data.xpos[self.geometry.human_body_ids].copy())
            actual_bodies = data.xpos[self.geometry.body_ids]
            differences = actual_bodies - target_body_positions[frame]
            errors.append(
                (
                    np.linalg.norm(differences[self.anchor_index]),
                    np.linalg.norm(differences[self.tracked_indices], axis=-1).mean(),
                    np.abs(pose[7:] - reference.qpos[frame, 7:]).mean(),
                )
            )
            return pose, differences

        record_state(0)
        reason = "complete"
        for frame in range(len(states) - 1):
            state = torch.tensor(np.r_[data.qpos, data.qvel], dtype=torch.float32)[None]
            observation = analytic_observation(state, previous, context, self.defaults)
            if history is None:
                history = observation[None].repeat(10, 1, 1)
            else:
                history = torch.cat((history[1:], observation[None]), dim=0)
            anchor = anchor_relative_obs(
                state[:, :3],
                state[:, 3:7],
                pelvis_positions[frame : frame + 1],
                pelvis_rotations[frame : frame + 1],
            )
            goal = torch.cat((goals[frame : frame + 1], anchor), dim=-1)
            action = self.actor(flatten_history_term_major(history), goal)
            if not torch.isfinite(action).all():
                reason = "nonfinite_action"
                break
            previous.copy_(action)
            targets = (
                DEFAULT_POSITIONS + ACTION_SCALE * action[0, self.to_named].numpy()
            )
            data.ctrl[self.geometry.actuators] = targets
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, data)
            if not np.isfinite(data.qpos).all():
                reason = "simulation_reset"
                break
            mujoco.mj_forward(self.model, data)
            actions.append(targets)

            target = frame + 1
            pose, differences = record_state(target)
            gravity = Rotation.from_quat(pose[[4, 5, 6, 3]]).inv().apply([0, 0, -1])[2]
            if abs(pose[2] - reference.qpos[target, 2]) > self.thresholds.anchor_height:
                reason = "anchor_height"
            elif (
                abs(gravity - target_gravity[target])
                > self.thresholds.projected_gravity
            ):
                reason = "anchor_orientation"
            elif (
                np.abs(differences[self.endpoint_indices, 2]).max()
                > self.thresholds.endpoint_height
            ):
                reason = "endpoint_height"
            if reason != "complete":
                break

        mean_errors = np.mean(errors, axis=0)
        complete = reason == "complete"
        metrics = dict(
            completed=complete,
            strict=bool(complete and (mean_errors < [0.15, 0.2, 0.4]).all()),
            reason=reason,
            frames=len(achieved),
            expected_frames=len(states),
            anchor_error_m=float(mean_errors[0]),
            body_error_m=float(mean_errors[1]),
            joint_error_rad=float(mean_errors[2]),
        )
        return (
            np.asarray(achieved),
            np.asarray(actions).reshape(-1, 29),
            np.asarray(positions),
            metrics,
        )


def write_rollout(path, qpos, targets, scale):
    return write_reference(path, qpos, scale, fps=REFERENCE_FPS, targets=targets)


def track(config):
    tracker = Tracker(config)
    reference, scale = load_reference(config.reference)
    states, targets, _, metrics = tracker.rollout(reference)
    output = Path(config.output).expanduser()
    output.mkdir(parents=True, exist_ok=False)
    write_rollout(output / "rollout.npz", states, targets, scale)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return output
