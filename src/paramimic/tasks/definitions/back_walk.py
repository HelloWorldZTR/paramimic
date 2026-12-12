"""Straight backward walking; backward pelvis displacement divided by duration."""

from paramimic.geometry.skeleton import HUMAN_FPS, PELVIS

from ..task import Task


def measure(positions):
    return (
        -(positions[:, -1, PELVIS, 0] - positions[:, 0, PELVIS, 0])
        * HUMAN_FPS
        / (positions.shape[1] - 1)
    )


TASK = Task(
    "back_walk",
    "Straight backward walking; backward pelvis displacement divided by duration.",
    "m/s",
    ((0.49, 1.39),),
    measure,
    prompts=(
        "A person walks backwards along a straight level path.",
        "A person takes backward walking steps in a straight line.",
        "A person walks straight backward on level ground.",
    ),
    text_parts=("action", "left_leg", "right_leg"),
    frame_bounds=(40, 120),
)
