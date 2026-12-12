"""Continuous circular walking controlled by signed angle (rad) and radius (m)."""

import torch

from paramimic.geometry.skeleton import LEFT_HIP, PELVIS, RIGHT_HIP, fit_circle

from ..task import Task


def heading_change(positions: torch.Tensor) -> torch.Tensor:
    """Measure signed body-heading change in radians, with left turns negative."""
    side = positions[:, :, LEFT_HIP, :2] - positions[:, :, RIGHT_HIP, :2]
    heading = torch.atan2(side[..., 1], side[..., 0])
    increments = heading[:, 1:] - heading[:, :-1]
    return -torch.atan2(increments.sin(), increments.cos()).sum(1)


def measure(positions: torch.Tensor) -> torch.Tensor:
    """Measure both controls from the same real, unpadded physical trajectory."""
    _, radius = fit_circle(positions[:, :, PELVIS, :2])
    return torch.stack((heading_change(positions), radius), dim=-1)


TASK = Task(
    "turn",
    "Ordinary forward walking along a continuous, approximately uniform circular arc; signed accumulated body heading change (right positive, left negative) and root path radius.",
    "rad,m",
    ((-3.55, 3.55), (0.5, 2.25)),
    measure,
    prompts=(
        "A person walks normally at a steady pace along a smooth circular arc, turning continuously throughout.",
        "A person walks forward with an ordinary gait, changing direction evenly along a circular path for the whole motion.",
        "A person keeps walking at a steady speed and turning uniformly along a smooth arc from start to finish.",
    ),
    text_parts=("action", "trajectory", "left_leg", "right_leg"),
    frame_bounds=(20, 120),
    minimum_command_magnitude=0.34,
)
