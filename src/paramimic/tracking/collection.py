"""Collect real simulator transitions for world-model and imagined policy updates."""

import torch

from .environment import simulator_state
from .supermimic.data.replay_buffer import ReplayBuffer


class ReplayCollector:
    def __init__(self, environment, context, capacity):
        self.environment = environment
        self.context = context
        self.motion = environment.command_manager.get_term("motion")
        self.buffer = ReplayBuffer(
            environment.num_envs, capacity, 71, 29, 33, environment.device
        )
        self.episode_starts = torch.ones(
            environment.num_envs, dtype=torch.bool, device=environment.device
        )
        self.ids = torch.arange(environment.num_envs, device=environment.device)
        environment.enable_terminal_capture()

    @torch.no_grad()
    def step(self, clean_action):
        environment = self.environment
        state = simulator_state(environment)
        context = self.context.read()
        frame = self.motion.time_steps.clone()
        clip = self.motion.clip_ids.clone()
        environment.step(clean_action)
        ended = environment.reset_buf.clone()
        manager = environment.termination_manager
        failed = manager.get_term("anchor_pos") | manager.get_term("anchor_ori")

        action = environment.action_manager.get_term("joint_pos")
        executed_action = action.executed_raw.clone()
        executed_action[ended] = environment.terminal_actions[ended]
        self.buffer.add(
            self.ids,
            state,
            clean_action,
            executed_action,
            context,
            environment.reward_buf.clone(),
            failed.float(),
            frame,
            clip,
            torch.zeros_like(ended),
            self.episode_starts,
        )
        terminal_ids = self.ids[ended]
        if len(terminal_ids):
            terminal_actions = torch.zeros_like(clean_action[ended])
            self.buffer.add(
                terminal_ids,
                environment.terminal_states[ended],
                terminal_actions,
                terminal_actions,
                context[ended],
                torch.zeros_like(environment.reward_buf[ended]),
                failed[ended].float(),
                self.motion.library.last_frame_of(frame[ended]).minimum(
                    frame[ended] + 1
                ),
                clip[ended],
                torch.ones_like(failed[ended]),
                torch.zeros_like(failed[ended]),
            )
            self.buffer.end_episode(terminal_ids)
        self.episode_starts = ended
        return ended
