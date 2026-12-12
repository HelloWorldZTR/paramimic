"""Diffusion reconstruction, physical root profiles, and task command losses."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional

from paramimic.backbones.diffusion import MOTION_DIM
from paramimic.geometry.skeleton import HUMAN_FPS
from paramimic.tasks import (
    TASK_NAMES,
    command_bounds,
    dimension_mask,
    measure_commands,
)

ROOT_TASKS = tuple(
    TASK_NAMES.index(name) for name in ("walk", "back_walk", "turn", "jog")
)
STRAIGHT_ROOT_TASKS = tuple(
    TASK_NAMES.index(name) for name in ("walk", "back_walk", "jog")
)


@dataclass
class LossStatistics:
    """Per-sequence numerators and denominators of an existing batch reduction."""

    numerator: torch.Tensor
    denominator: torch.Tensor

    def mean(self):
        return self.numerator.sum() / self.denominator.sum().clamp_min(1)


def reduce_loss(numerator, denominator, statistics):
    """Return reduction statistics on request, otherwise the scalar objective."""
    result = LossStatistics(numerator, denominator)
    return result if statistics else result.mean()


class LossMetrics(dict):
    """Detached scalar terms with batch statistics for task/source diagnostics."""

    def __init__(self, terms, weights):
        super().__init__({name: term.mean().detach() for name, term in terms.items()})
        self.weights = dict(weights)
        self.statistics = {
            name: LossStatistics(term.numerator.detach(), term.denominator.detach())
            for name, term in terms.items()
        }


def combine_losses(terms, weights):
    """Apply objective weights once and retain every term for logging."""
    loss = sum(weights[name] * term.mean() for name, term in terms.items())
    return loss, LossMetrics(terms, weights)


def root_signals(motion: torch.Tensor) -> torch.Tensor:
    """Convert [..., 205] motion to [..., 2] horizontal speed (m/s) and yaw rate (rad/s)."""
    return torch.stack(
        [motion[..., 1:3].norm(dim=-1) * HUMAN_FPS, motion[..., 3] * HUMAN_FPS], -1
    )


def smooth_profile(values: torch.Tensor, valid: torch.Tensor, window: int = HUMAN_FPS):
    """Average [batch, frames, channels] values in nonoverlapping one-second windows."""
    output = torch.zeros_like(values)
    for start in range(0, values.shape[1], window):
        stop = min(start + window, values.shape[1])
        mask = valid[:, start:stop, None].to(values)
        average = (values[:, start:stop] * mask).sum(1, keepdim=True) / mask.sum(
            1, keepdim=True
        ).clamp_min(1)
        output[:, start:stop] = average
    return output


def profile_targets(batch):
    """Use command speed for straight locomotion and measured profiles for turns."""
    valid = (
        torch.arange(batch["motion"].shape[1], device=batch["motion"].device)[None]
        < batch["lengths"][:, None] - 1
    )
    values = smooth_profile(root_signals(batch["motion"]), valid)
    commands = batch["quantity"]
    straight = torch.isin(batch["task"], batch["task"].new_tensor(STRAIGHT_ROOT_TASKS))
    values[straight, :, 0] = commands[straight, 0, None]
    values[straight, :, 1] = 0
    available = valid[..., None].expand_as(values).clone()
    available &= torch.isin(batch["task"], batch["task"].new_tensor(ROOT_TASKS))[
        :, None, None
    ]
    return values, valid, available


class ReconstructionLoss(nn.Module):
    """Mean normalized motion reconstruction error, with extra weight on root features."""

    def __init__(self, root_feature_weight=5.0):
        super().__init__()
        self.root_feature_weight = root_feature_weight

    def forward(self, prediction, target, mask, lengths, statistics=False):
        weights = prediction.new_ones(MOTION_DIM)
        weights[:4] = self.root_feature_weight
        per_frame = ((prediction - target).square() * weights).mean(-1)
        numerator = (per_frame * mask).sum(1) / lengths
        return reduce_loss(numerator, torch.ones_like(numerator), statistics)


class RootProfileLoss(nn.Module):
    """Masked mean squared error for physical speed or yaw profiles."""

    def forward(self, prediction, target, available, statistics=False):
        numerator = ((prediction - target).square() * available).sum(1)
        return reduce_loss(numerator, available.sum(1), statistics)


class CommandLoss(nn.Module):
    """Range-normalized task command error, averaged over active dimensions."""

    def forward(
        self, skeleton, motion, task_indices, lengths, commands, statistics=False
    ):
        actual = measure_commands(skeleton, motion, task_indices, lengths)
        bounds = command_bounds(commands, task_indices)
        error = (actual - commands) / (bounds[..., 1] - bounds[..., 0])
        mask = dimension_mask(task_indices)
        terms = functional.smooth_l1_loss(
            error, torch.zeros_like(error), reduction="none"
        )
        numerator = (terms * mask).sum(-1) / mask.sum(-1)
        return reduce_loss(numerator, torch.ones_like(numerator), statistics)


class DenoisingLoss(nn.Module):
    """Shared denoising computation for reconstruction and physical root-profile losses."""

    def __init__(self, root_feature_weight=5.0):
        super().__init__()
        self.reconstruction = ReconstructionLoss(root_feature_weight)
        self.profile = RootProfileLoss()

    def forward(self, model, batch, target, valid, available):
        """Return physical predicted motion and unweighted reconstruction/speed/yaw losses."""
        clean, conditioning = model.inputs(batch)
        # Noise affects only 205 motion channels; 408 local text channels stay fixed.
        timesteps = torch.randint(len(model.alphas), (len(clean),), device=clean.device)
        alpha = model.alphas[timesteps, None, None]
        noisy = torch.cat(
            [
                alpha.sqrt() * clean[..., :MOTION_DIM]
                + (1 - alpha).sqrt() * torch.randn_like(clean[..., :MOTION_DIM]),
                clean[..., MOTION_DIM:],
            ],
            -1,
        )
        prediction = model.predict(noisy, conditioning, timesteps, batch)
        reconstruction = self.reconstruction(
            prediction[..., :MOTION_DIM],
            clean[..., :MOTION_DIM],
            batch["mask"],
            batch["lengths"],
            statistics=True,
        )
        motion = model.decode(prediction)
        profile = smooth_profile(root_signals(motion), valid)
        speed = self.profile(
            profile[..., 0], target[..., 0], available[..., 0], statistics=True
        )
        yaw = self.profile(
            profile[..., 1], target[..., 1], available[..., 1], statistics=True
        )
        return motion, dict(reconstruction=reconstruction, speed=speed, yaw=yaw)


class MotionControlLoss(nn.Module):
    """Supervised reconstruction, physical root profiles, and task command following."""

    def __init__(
        self,
        reconstruction=1.0,
        root_feature_weight=5.0,
        command_weight=0.2,
        speed_weight=0.1,
        yaw_weight=0.1,
    ):
        super().__init__()
        self.denoising = DenoisingLoss(root_feature_weight)
        self.command = CommandLoss()
        self.reconstruction_weight = reconstruction
        self.command_weight = command_weight
        self.speed_weight = speed_weight
        self.yaw_weight = yaw_weight

    def forward(self, model, skeleton, batch):
        """Return the scalar objective and detached metrics."""
        target, valid, available = profile_targets(batch)
        motion, terms = self.denoising(model, batch, target, valid, available)
        command = (
            self.command(
                skeleton,
                motion,
                batch["task"],
                batch["lengths"],
                batch["quantity"],
                statistics=True,
            )
            if self.command_weight
            else LossStatistics(
                motion.new_zeros(len(motion)), motion.new_ones(len(motion))
            )
        )
        return combine_losses(
            dict(terms, command=command),
            dict(
                reconstruction=self.reconstruction_weight,
                command=self.command_weight,
                speed=self.speed_weight,
                yaw=self.yaw_weight,
            ),
        )
