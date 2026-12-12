"""Reference-only vertical and end-effector tracking reward extensions."""

from dataclasses import dataclass

import torch

from paramimic.g1 import ENDPOINT_NAMES, FOOT_BODY_NAMES
from paramimic.tracking.supermimic.envs.mdp.rewards import (
    TrackingRewardCfg,
    reanchor_reference,
)
from paramimic.tracking.supermimic.world_model.heads import AnalyticHeads as BaseHeads

EXTRA_REWARD_TERM_NAMES: tuple[str, ...] = (
    "eef_position",
    "foot_locking",
    "root_height",
    "root_vertical_velocity",
    "foot_height",
    "foot_velocity",
    "root_xy_position",
    "root_xy_velocity",
    "relative_foot_position",
)


@dataclass
class RewardCfg(TrackingRewardCfg):
    eef_weight: float = 1.0
    eef_std_m: float = 0.15
    foot_lock_weight: float = 0.5
    foot_position_std_m: float = 0.05
    foot_speed_std_m_s: float = 0.1
    reference_ankle_height_contact_m: float = 0.08
    reference_ankle_speed_contact_m_s: float = 0.2
    lock_max_root_speed_z: float = 0.15
    root_height_weight: float = 2.0
    root_height_std_m: float = 0.12
    root_velocity_weight: float = 1.0
    root_velocity_std_m_s: float = 0.6
    foot_height_weight: float = 2.0
    foot_height_std_m: float = 0.10
    foot_velocity_weight: float = 0.5
    foot_velocity_std_m_s: float = 0.6
    phase_floor: float = 0.0
    phase_root_vertical_speed_m_s: float = 0.6
    phase_both_feet_height_m: float = 0.16
    phase_swing_foot_height_m: float = 0.35
    limb_phase_floor: float = 1.0
    eef_phase_floor: float = 1.0
    relative_foot_position_weight: float = 0.0
    relative_foot_position_std_m: float = 0.15
    root_xy_position_weight: float = 1.0
    root_xy_position_std_m: float = 0.15
    root_xy_velocity_weight: float = 0.5
    root_xy_velocity_std_m_s: float = 0.5

    @property
    def max_step_reward(self):
        return super().max_step_reward + self.dt * (
            self.eef_weight
            + self.foot_lock_weight
            + self.root_height_weight
            + self.root_velocity_weight
            + self.foot_height_weight
            + self.foot_velocity_weight
            + self.root_xy_position_weight
            + self.root_xy_velocity_weight
            + self.relative_foot_position_weight
        )


def tracking_kernel(squared_error, standard_deviation):
    """Cauchy kernel avoids exponential underflow for large tracking errors."""
    return 1.0 / (1.0 + squared_error / standard_deviation**2)


def extra_terms(
    positions,
    velocities,
    reference_positions,
    reference_velocities,
    aligned_positions,
    feet,
    end_effectors,
    anchor_index,
    configuration,
):
    root_speed = reference_velocities[..., anchor_index, 2].abs()
    stance = (
        (
            reference_positions[..., feet, 2]
            < configuration.reference_ankle_height_contact_m
        )
        & (
            reference_velocities[..., feet, :].norm(dim=-1)
            < configuration.reference_ankle_speed_contact_m_s
        )
        & (root_speed[..., None] < configuration.lock_max_root_speed_z)
    ).detach()
    eef_error = (
        (positions[..., end_effectors, :] - aligned_positions[..., end_effectors, :])
        .square()
        .sum(-1)
    )
    foot_error = (
        (positions[..., feet, :] - reference_positions[..., feet, :]).square().sum(-1)
    )
    foot_speed = velocities[..., feet, :].square().sum(-1)
    root_height_error = (
        positions[..., anchor_index, 2] - reference_positions[..., anchor_index, 2]
    ).square()
    root_velocity_error = (
        velocities[..., anchor_index, 2] - reference_velocities[..., anchor_index, 2]
    ).square()
    foot_height_error = (
        positions[..., feet, 2] - reference_positions[..., feet, 2]
    ).square()
    foot_velocity_error = (
        (velocities[..., feet, :] - reference_velocities[..., feet, :]).square().sum(-1)
    )
    active = (
        (
            (root_speed > configuration.phase_root_vertical_speed_m_s)
            | (
                reference_positions[..., feet, 2].amin(-1)
                > configuration.phase_both_feet_height_m
            )
            | (
                reference_positions[..., feet, 2].amax(-1)
                > configuration.phase_swing_foot_height_m
            )
        )
        .to(positions.dtype)
        .detach()
    )
    phase = configuration.phase_floor + (1.0 - configuration.phase_floor) * active
    limb_phase = (
        configuration.limb_phase_floor + (1.0 - configuration.limb_phase_floor) * active
    )
    eef_phase = (
        configuration.eef_phase_floor + (1.0 - configuration.eef_phase_floor) * active
    )
    actual_offsets = positions[..., feet, :] - positions[
        ..., anchor_index, :
    ].unsqueeze(-2)
    reference_offsets = aligned_positions[..., feet, :] - aligned_positions[
        ..., anchor_index, :
    ].unsqueeze(-2)
    relative_foot_error = (actual_offsets - reference_offsets).square().sum(-1)
    root_xy_error = (
        (positions[..., anchor_index, :2] - reference_positions[..., anchor_index, :2])
        .square()
        .sum(-1)
    )
    root_xy_velocity_error = (
        (
            velocities[..., anchor_index, :2]
            - reference_velocities[..., anchor_index, :2]
        )
        .square()
        .sum(-1)
    )
    dense_eef = tracking_kernel(eef_error, configuration.eef_std_m).mean(-1)
    exponential_eef = torch.exp(-eef_error / 0.1**2).mean(-1)
    return {
        "eef_position": configuration.dt
        * configuration.eef_weight
        * (eef_phase * dense_eef + (1.0 - eef_phase) * exponential_eef),
        "foot_locking": configuration.dt
        * configuration.foot_lock_weight
        * (
            stance
            * torch.exp(
                -foot_error / configuration.foot_position_std_m**2
                - foot_speed / configuration.foot_speed_std_m_s**2
            )
        ).mean(-1),
        "root_height": configuration.dt
        * phase
        * configuration.root_height_weight
        * tracking_kernel(root_height_error, configuration.root_height_std_m),
        "root_vertical_velocity": configuration.dt
        * phase
        * configuration.root_velocity_weight
        * tracking_kernel(root_velocity_error, configuration.root_velocity_std_m_s),
        "foot_height": configuration.dt
        * limb_phase
        * configuration.foot_height_weight
        * tracking_kernel(foot_height_error, configuration.foot_height_std_m).amin(-1),
        "relative_foot_position": configuration.dt
        * configuration.relative_foot_position_weight
        * tracking_kernel(
            relative_foot_error, configuration.relative_foot_position_std_m
        ).mean(-1),
        "root_xy_position": configuration.dt
        * configuration.root_xy_position_weight
        * tracking_kernel(root_xy_error, configuration.root_xy_position_std_m),
        "root_xy_velocity": configuration.dt
        * configuration.root_xy_velocity_weight
        * tracking_kernel(
            root_xy_velocity_error, configuration.root_xy_velocity_std_m_s
        ),
        "foot_velocity": configuration.dt
        * limb_phase
        * configuration.foot_velocity_weight
        * tracking_kernel(
            foot_velocity_error, configuration.foot_velocity_std_m_s
        ).mean(-1),
    }


class TrackingAnalyticHeads(BaseHeads):
    """Extend SuperMimic analytic reward heads with vertical and EEF shaping."""

    reward_term_names: tuple[str, ...] = (
        BaseHeads.reward_term_names + EXTRA_REWARD_TERM_NAMES
    )

    def __init__(self, fk, tracked_body_names, *args, reward_options=None, **kwargs):
        kwargs["reward_cfg"] = RewardCfg(**(reward_options or {}))
        super().__init__(fk, tracked_body_names, *args, **kwargs)
        self.feet = [tracked_body_names.index(name) for name in FOOT_BODY_NAMES]
        self.eef = [tracked_body_names.index(name) for name in ENDPOINT_NAMES]

    def reward(self, next_state, action, previous_action, reference, bodies=None):
        body_states = bodies if bodies is not None else self.robot_bodies(next_state)
        terms = super().reward(
            next_state, action, previous_action, reference, bodies=body_states
        )
        anchor = self.anchor_index
        aligned, _ = reanchor_reference(
            reference.body_pos_w,
            reference.body_quat_w,
            reference.body_pos_w[..., anchor, :],
            reference.body_quat_w[..., anchor, :],
            body_states["pos"][..., anchor, :],
            body_states["quat"][..., anchor, :],
        )
        shaped = extra_terms(
            body_states["pos"],
            body_states["lin_vel"],
            reference.body_pos_w,
            reference.body_lin_vel_w,
            aligned,
            self.feet,
            self.eef,
            anchor,
            self.reward_cfg,
        )
        terms.update(shaped)
        terms["total"] = terms["total"] + sum(shaped.values())
        return terms
