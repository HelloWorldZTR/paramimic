"""Task-weighted G1 reference resets with clip-local clocks."""

from dataclasses import dataclass, field
import json
from pathlib import Path

from mjlab.tasks.tracking.mdp.commands import MotionCommand, MotionCommandCfg
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat
import torch
import torch.nn.functional as functional

from paramimic.g1 import FOOT_BODY_NAMES
from paramimic.tasks import TASK_NAMES

from .reference import ReferenceLibrary


class ClipCommand(MotionCommand):
    def __init__(self, config, environment):
        super().__init__(config, environment)
        metadata = json.loads(Path(config.metadata).read_text())
        if (
            list(self.robot.joint_names) != metadata["joint_names"]
            or list(self.robot.body_names) != metadata["body_names"]
        ):
            raise ValueError(
                "Prepared reference order differs from the training G1 XML"
            )

        self.ends = torch.tensor(metadata["ends"], device=self.device)
        self.starts = torch.cat((self.ends.new_zeros(1), self.ends[:-1]))
        self.reset_sizes = self.ends - self.starts - 2
        self.clip_ids = torch.zeros_like(self.time_steps)
        self.pending_reset = torch.zeros_like(self.time_steps, dtype=torch.bool)
        self.sample_counts = torch.zeros_like(self.ends)

        tasks = metadata["tasks"]
        self.task_names = [name for name in TASK_NAMES if name in tasks]
        self.task_weights = torch.tensor(
            [config.task_weights.get(name, 1.0) for name in self.task_names],
            device=self.device,
        )
        if not (torch.isfinite(self.task_weights) & (self.task_weights > 0)).all():
            raise ValueError(
                "Each task represented in the data needs a positive weight"
            )
        self.task_clips = [
            torch.tensor(
                [index for index, task in enumerate(tasks) if task == name],
                device=self.device,
            )
            for name in self.task_names
        ]

        arrays = {
            "joint_pos": self.motion.joint_pos,
            "joint_vel": self.motion.joint_vel,
            "body_pos_w": self.motion._body_pos_w,
            "body_quat_w": self.motion._body_quat_w,
            "body_lin_vel_w": self.motion._body_lin_vel_w,
            "body_ang_vel_w": self.motion._body_ang_vel_w,
        }
        self.library = ReferenceLibrary(
            arrays,
            self.ends,
            list(self.robot.body_names),
            self.robot.data.default_joint_pos[0],
        )
        self.phase_cdf = self._phase_distribution(tasks)

    def _phase_distribution(self, tasks):
        """Upweight active kick and jump frames and their 0.2 s neighborhoods."""
        scores = torch.ones(self.motion.time_step_total, device=self.device)
        body_names = self.robot.body_names
        ankle_indices = [body_names.index(name) for name in FOOT_BODY_NAMES]
        pelvis = self.library.root_index
        velocity = self.motion._body_lin_vel_w
        boundaries = zip([0, *self.ends[:-1].tolist()], self.ends.tolist())
        for task, (start, stop) in zip(tasks, boundaries):
            if task in ("kick", "jump"):
                root_speed = velocity[start:stop, pelvis, 2].abs()
                ankle_speed = velocity[start:stop, ankle_indices].norm(dim=-1).amax(-1)
                active = ((root_speed > 0.3) | (ankle_speed > 0.6)).float()
                padded = functional.max_pool1d(
                    active[None, None], 21, stride=1, padding=10
                ).flatten()
                scores[start:stop] += 3 * padded
        offsets = torch.arange(int(self.reset_sizes.max()), device=self.device)
        frames = (self.starts[:, None] + offsets).clamp_max(len(scores) - 1)
        valid = offsets < self.reset_sizes[:, None]
        cdf = (scores[frames] * valid).cumsum(-1)
        return cdf / cdf[:, -1:]

    def _uniform_sampling(self, environment_ids):
        count = len(environment_ids)
        task_ids = torch.multinomial(self.task_weights, count, replacement=True)
        clip_ids = torch.empty_like(task_ids)
        for task_index, clips in enumerate(self.task_clips):
            selected = task_ids == task_index
            choices = torch.randint(
                len(clips), (int(selected.sum()),), device=self.device
            )
            clip_ids[selected] = clips[choices]
        offsets = (
            torch.rand(count, device=self.device) * self.reset_sizes[clip_ids]
        ).long()
        phase_offsets = torch.searchsorted(
            self.phase_cdf[clip_ids].contiguous(),
            torch.rand(count, 1, device=self.device),
            right=True,
        ).squeeze(-1)
        use_phase = torch.rand(count, device=self.device) < self.cfg.phase_probability
        offsets = torch.where(use_phase, phase_offsets, offsets)
        offsets[torch.rand(count, device=self.device) < self.cfg.start_probability] = 0
        self.clip_ids[environment_ids] = clip_ids
        self.time_steps[environment_ids] = self.starts[clip_ids] + offsets
        self.pending_reset[environment_ids] = True
        self.sample_counts += torch.bincount(clip_ids, minlength=len(self.ends))

    def refresh_reference_frame(self):
        anchor_position = self.anchor_pos_w[:, None, :]
        anchor_rotation = self.anchor_quat_w[:, None, :]
        robot_position = self.robot_anchor_pos_w[:, None, :].clone()
        robot_position[..., 2] = anchor_position[..., 2]
        relative_yaw = yaw_quat(
            quat_mul(self.robot_anchor_quat_w[:, None, :], quat_inv(anchor_rotation))
        ).expand(-1, len(self.cfg.body_names), -1)
        self.body_quat_relative_w = quat_mul(relative_yaw, self.body_quat_w)
        self.body_pos_relative_w = robot_position + quat_apply(
            relative_yaw, self.body_pos_w - anchor_position
        )

    def _update_command(self):
        # mjlab computes commands after auto-reset. Keep the selected first frame.
        self.time_steps += (~self.pending_reset).long()
        self.pending_reset.zero_()
        self.refresh_reference_frame()

    def sampling_report(self):
        return {
            task: int(self.sample_counts[clips].sum())
            for task, clips in zip(self.task_names, self.task_clips)
        }


@dataclass(kw_only=True)
class ClipCommandCfg(MotionCommandCfg):
    metadata: str
    start_probability: float = 0.35
    phase_probability: float = 0.2
    task_weights: dict = field(default_factory=dict)

    def build(self, environment):
        return ClipCommand(self, environment)
