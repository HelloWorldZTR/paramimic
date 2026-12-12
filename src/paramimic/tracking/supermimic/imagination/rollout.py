# Adapted from SuperMimic-Reproduced (https://github.com/CuboiLeo/SuperMimic-Reproduced, commit ba61053)
# Copyright (c) 2026 Yuxi Liu
# Licensed under the MIT License (see licenses/SuperMimic-Reproduced.txt).

"""Imagined rollouts through the world model (paper §3.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from paramimic.tracking.supermimic.data.replay_buffer import StartBatch
from paramimic.tracking.supermimic.imagination.compiled import ImagStep
from paramimic.tracking.supermimic.policy.nets import Policy
from paramimic.tracking.supermimic.world_model.heads import (
    ReferenceFrame,
    add_anchor_noise,
    add_observation_noise,
    analytic_observation,
    anchor_relative_obs,
    flatten_history_term_major,
    reference_at,
)
from paramimic.tracking.supermimic.world_model.world_model import WorldModel

if TYPE_CHECKING:
    from paramimic.tracking.supermimic.envs.mdp.motion_library import (
        MotionLibraryProtocol,
    )


@dataclass
class ImagRollout:
    states: torch.Tensor  # (H+1, n, 71)
    actions: torch.Tensor  # (H, n, 29)
    rewards: torch.Tensor  # (H, n)      r_{t+1}
    dhat: torch.Tensor  # (H+1, n)    predicted termination prob of s_t (d_0 = 0)
    survival: torch.Tensor  # (H+1, n)    c_t
    goals: torch.Tensor  # (H+1, n, 680)
    e_root: torch.Tensor  # (H+1, n, 4)
    frames: torch.Tensor  # (H+1, n)
    reward_terms: dict  # mean of each reward term over the rollout (diagnostics)


def imagine(
    wm: WorldModel,
    policy: Policy,
    lib: MotionLibraryProtocol,
    start: StartBatch,
    horizon: int,
    future_frames: int = 10,
    obs_noise: bool = True,
    step_fn: ImagStep | None = None,
    anchor_obs: bool = False,
) -> ImagRollout:
    device = start.state.device
    n = start.state.shape[0]
    q0 = lib.default_joint_pos
    step_fn = step_fn or ImagStep(wm, q0)
    reward_term_names = step_fn.reward_term_names
    ai = wm.heads.anchor_index

    def make_goal(frame_t, ref_t, anchor_pose):
        g = lib.goal_window(frame_t, future_frames)
        if not anchor_obs:
            return g
        rel = anchor_relative_obs(
            anchor_pose[..., 0:3],
            anchor_pose[..., 3:7],
            ref_t.body_pos_w[..., ai, :],
            ref_t.body_quat_w[..., ai, :],
        )
        return torch.cat([g, add_anchor_noise(rel, enabled=obs_noise)], dim=-1)

    # Initial observation history from the logged states/actions (noise re-sampled per frame).
    hist = [
        add_observation_noise(
            analytic_observation(
                start.hist_states[i], start.hist_actions[i], start.xi, q0
            ),
            enabled=obs_noise,
        )
        for i in range(start.hist_states.shape[0])
    ]
    s = start.state
    frame = start.frame.clone()
    a_prev = start.prev_action
    c = torch.ones(n, device=device)

    states = [s]
    actions, rewards = [], []
    dhats, survivals, frames = [torch.zeros(n, device=device)], [c], [frame]
    # All target frames of the rollout are known up front (frame + t, clamped at the clip end):
    # gather / FK the references for every step in one batched call.
    last = lib.last_frame_of(frame)
    frames_all = torch.minimum(
        frame[None, :] + torch.arange(horizon + 1, device=device)[:, None],
        last[None, :],
    )  # (H+1, n)
    ref_all = reference_at(lib, frames_all.reshape(-1))

    def ref_at(t):
        sl = slice(t * n, (t + 1) * n)
        return ReferenceFrame(
            ref_all.body_pos_w[sl],
            ref_all.body_quat_w[sl],
            ref_all.body_lin_vel_w[sl],
            ref_all.body_ang_vel_w[sl],
            ref_all.root_pos_w[sl],
            ref_all.root_quat_w[sl],
        )

    ref = ref_at(0)
    if anchor_obs:
        b0 = wm.heads.robot_bodies(s)
        anchor_pose = torch.cat([b0["pos"][..., ai, :], b0["quat"][..., ai, :]], dim=-1)
    else:
        anchor_pose = None
    goals = [make_goal(frame, ref, anchor_pose)]
    e_roots = [wm.heads.root_error_features(s, ref)]
    term_sum = torch.zeros(len(reward_term_names), device=device)

    for t in range(horizon):
        obs_flat = flatten_history_term_major(torch.stack(hist, 0))
        a = policy(obs_flat, goals[-1])
        # Rewards and failure features describe s[t+1], matched to reference[t+1].
        next_reference = ref_at(t + 1)
        s_next, r, term_vec, logits, obs_clean, anchor_pose = step_fn(
            s, a, a_prev, start.xi, next_reference
        )
        d = torch.sigmoid(logits)
        c = c * (1.0 - d)
        term_sum += term_vec.detach().mean(-1)

        frame = frames_all[t + 1]
        ref = next_reference
        hist = hist[1:] + [add_observation_noise(obs_clean, enabled=obs_noise)]
        a_prev = a
        s = s_next
        states.append(s)
        actions.append(a)
        rewards.append(r)
        dhats.append(d)
        survivals.append(c)
        goals.append(make_goal(frame, ref, anchor_pose))
        e_roots.append(wm.heads.root_error_features(s, ref))
        frames.append(frame)

    return ImagRollout(
        states=torch.stack(states),
        actions=torch.stack(actions),
        rewards=torch.stack(rewards),
        dhat=torch.stack(dhats),
        survival=torch.stack(survivals),
        goals=torch.stack(goals),
        e_root=torch.stack(e_roots),
        frames=torch.stack(frames),
        reward_terms={
            k: float(v / horizon) for k, v in zip(reward_term_names, term_sum.tolist())
        },
    )
