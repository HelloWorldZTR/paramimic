"""Describe a training task and its physical command coordinates."""

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from paramimic.geometry.skeleton import HUMAN_FPS, PELVIS


def path_speed(positions: torch.Tensor) -> torch.Tensor:
    """Horizontal pelvis path length divided by clip duration at 20 Hz."""
    displacement = positions[:, 1:, PELVIS, :2] - positions[:, :-1, PELVIS, :2]
    return displacement.norm(dim=-1).sum(1) * HUMAN_FPS / (positions.shape[1] - 1)


@dataclass(frozen=True)
class Task:
    name: str
    description: str
    unit: str
    bounds: tuple
    measure_positions: Callable
    prompts: tuple
    text_parts: tuple
    frame_bounds: tuple[int, int]
    minimum_command_magnitude: float = 0.0

    @property
    def index(self):
        from .registry import TASK_NAMES

        return TASK_NAMES.index(self.name)

    @property
    def dimensions(self):
        return len(self.bounds)

    def accepts(self, quantity, frames):
        """Check generated clip duration and measured command bounds."""
        values = np.asarray(quantity).reshape(-1)
        return (
            len(values) == self.dimensions
            and self.frame_bounds[0] <= frames <= self.frame_bounds[1]
            and all(
                lower - 1e-6 <= value <= upper + 1e-6
                for value, (lower, upper) in zip(values, self.bounds)
            )
            and abs(values[0]) >= self.minimum_command_magnitude
        )
