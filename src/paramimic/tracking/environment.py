"""Configure mjlab and preserve terminal states for dynamics-model training."""

from dataclasses import fields
from functools import partial
import json
from pathlib import Path

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers import ObservationGroupCfg, ObservationTermCfg, TerminationTermCfg
from mjlab.tasks.registry import load_env_cfg
from mjlab.tasks.tracking import mdp
import torch

from paramimic.g1 import (
    ACTION_SCALE,
    ARMATURE,
    CONTROL_TIMESTEP,
    DEFAULT_POSITIONS,
    DERIVATIVE,
    EFFORT_LIMITS,
    JOINT_NAMES,
    PROPORTIONAL,
    TRACKED_BODY_NAMES,
    control_substeps,
)
from paramimic.g1.geometry import G1Geometry, robot_spec

from .clip_command import ClipCommandCfg
from .supermimic.envs.actions import NoisyJointPositionActionCfg
from .termination import (
    post_step_anchor_height,
    post_step_anchor_orientation,
    reference_finished,
)


def build_configuration(config):
    if int(config.environment.num_envs) < 1:
        raise ValueError("environment.num_envs must be positive")
    if float(config.model_based.action_noise_std) < 0:
        raise ValueError("model_based.action_noise_std must be non-negative")
    if (
        float(config.termination.anchor_height) <= 0
        or float(config.termination.projected_gravity) <= 0
    ):
        raise ValueError("Termination thresholds must be positive")
    directory = Path(config.references).expanduser().resolve()
    metadata = json.loads((directory / "clips.json").read_text())
    lengths = [
        end - start for start, end in zip([0, *metadata["ends"]], metadata["ends"])
    ]
    if (max(lengths) - 1) * CONTROL_TIMESTEP > config.environment.episode_seconds:
        raise ValueError("The training timeout is shorter than the longest reference")
    if not all(
        0 <= value <= 1
        for value in (
            config.environment.start_probability,
            config.sampling.phase_probability,
        )
    ):
        raise ValueError("Reset probabilities must be in [0, 1]")

    xml = Path(config.robot.xml).expanduser().resolve()
    environment = load_env_cfg("Mjlab-Tracking-Flat-Unitree-G1", play=False)
    environment.seed = config.seed
    environment.scene.num_envs = config.environment.num_envs
    environment.sim.nconmax = config.environment.nconmax
    environment.sim.njmax = config.environment.njmax
    environment.sim.mujoco.timestep = float(config.robot.timestep)
    environment.decimation = control_substeps(config.robot.timestep)
    environment.episode_length_s = float(config.environment.episode_seconds)
    actuators = tuple(
        BuiltinPositionActuatorCfg(
            target_names_expr=(name,),
            stiffness=float(PROPORTIONAL[index]),
            damping=float(DERIVATIVE[index]),
            effort_limit=float(EFFORT_LIMITS[index]),
            armature=float(ARMATURE[index]),
        )
        for index, name in enumerate(JOINT_NAMES)
    )
    environment.scene.entities["robot"] = EntityCfg(
        spec_fn=partial(robot_spec, xml),
        init_state=EntityCfg.InitialStateCfg(
            joint_pos=dict(zip(JOINT_NAMES, DEFAULT_POSITIONS.tolist()))
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=actuators, soft_joint_pos_limit_factor=0.9
        ),
    )
    old_action = environment.actions["joint_pos"]
    action_fields = {
        field.name: getattr(old_action, field.name) for field in fields(old_action)
    }
    action_fields.update(
        scale=dict(zip(JOINT_NAMES, ACTION_SCALE.tolist())), use_default_offset=True
    )
    environment.actions["joint_pos"] = NoisyJointPositionActionCfg(
        **action_fields, noise_std=config.model_based.action_noise_std
    )

    old_command = environment.commands["motion"]
    command_fields = {
        field.name: getattr(old_command, field.name) for field in fields(old_command)
    }
    command_fields.update(
        motion_file=str(directory / "motions.npz"),
        sampling_mode="uniform",
        anchor_body_name="pelvis",
        body_names=TRACKED_BODY_NAMES,
    )
    environment.commands["motion"] = ClipCommandCfg(
        **command_fields,
        metadata=str(directory / "clips.json"),
        start_probability=config.environment.start_probability,
        phase_probability=config.sampling.phase_probability,
        task_weights=dict(config.sampling.task_weights),
    )
    environment.terminations["reference_end"] = TerminationTermCfg(
        func=reference_finished, time_out=False
    )
    environment.terminations["anchor_pos"].func = post_step_anchor_height
    environment.terminations["anchor_pos"].params[
        "threshold"
    ] = config.termination.anchor_height
    environment.terminations["anchor_ori"].func = post_step_anchor_orientation
    environment.terminations["anchor_ori"].params[
        "threshold"
    ] = config.termination.projected_gravity
    environment.terminations.pop("ee_body_pos", None)
    environment.rewards.pop("self_collisions", None)
    environment.rewards["joint_limit"].weight = -2.0

    # The actor builds its own analytic observation from raw simulator state.
    environment.observations = {
        "reference": ObservationGroupCfg(
            terms={
                "command": ObservationTermCfg(
                    func=mdp.generated_commands, params={"command_name": "motion"}
                )
            },
            concatenate_terms=True,
        )
    }
    foot_geoms = G1Geometry(robot_spec(xml).compile()).foot_geom_names()
    environment.events["foot_friction"].params["asset_cfg"].geom_names = foot_geoms
    environment.events["base_com"].params["asset_cfg"].body_names = ("pelvis",)
    environment.events.pop("encoder_bias", None)
    # The world model does not observe external velocity pushes.
    environment.events.pop("push_robot", None)
    return environment


def simulator_state(environment):
    """Pack [qpos, qvel] with the root translation relative to each environment."""
    states = torch.cat(
        (environment.sim.data.qpos[:], environment.sim.data.qvel[:]), dim=-1
    )
    states[:, :3] -= environment.scene.env_origins
    return states


class TrackingEnvironment(ManagerBasedRlEnv):
    def reset(self, **kwargs):
        observations, extras = super().reset(**kwargs)
        command = self.command_manager.get_term("motion")
        command.refresh_reference_frame()
        command.pending_reset.zero_()
        return observations, extras

    def _reset_idx(self, env_ids=None):
        if hasattr(self, "terminal_states") and env_ids is not None:
            self.terminal_states[env_ids] = simulator_state(self)[env_ids]
            action = self.action_manager.get_term("joint_pos")
            self.terminal_actions[env_ids] = action.executed_raw[env_ids]
        return super()._reset_idx(env_ids)

    def enable_terminal_capture(self):
        self.terminal_states = torch.zeros(self.num_envs, 71, device=self.device)
        self.terminal_actions = torch.zeros(self.num_envs, 29, device=self.device)
