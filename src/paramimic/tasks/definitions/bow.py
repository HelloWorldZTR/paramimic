"""Standing bow and return; peak forward torso pitch in the pelvis heading frame."""

import torch

from paramimic.geometry.skeleton import (
    LEFT_SHOULDER,
    PELVIS,
    RIGHT_SHOULDER,
    hip_frame,
)

from ..task import Task


def pitch(positions):
    """Peak torso pitch in instantaneous pelvis heading, in radians."""
    forward, _ = hip_frame(positions)
    torso = (
        positions[:, :, LEFT_SHOULDER] + positions[:, :, RIGHT_SHOULDER]
    ) / 2 - positions[:, :, PELVIS]
    return torch.atan2((torso[..., :2] * forward).sum(-1), torso[..., 2])


def measure(positions):
    return pitch(positions).amax(1)


TASK = Task(
    "bow",
    "Standing bow and return; peak forward torso pitch in the pelvis heading frame.",
    "rad",
    ((0.2, 1.69),),
    measure,
    prompts=(
        "A person stands in place, bows forward from the waist, and returns upright.",
        "A standing person bends forward in a bow and straightens back up.",
        "A person bows forward while standing in place, then returns to an upright posture.",
    ),
    text_parts=("action", "spine"),
    frame_bounds=(16, 120),
)
