"""Rightward sidestep; maximum rightward pelvis displacement."""

from ..task import Task


def measure(positions):
    root = positions[:, :, 0]
    return -(root[:, :, 1] - root[:, :1, 1]).amin(1)


TASK = Task(
    "sidestep",
    "Rightward sidestep; maximum rightward pelvis displacement.",
    "m",
    ((0.52, 1.02),),
    measure,
    prompts=(
        "A person steps sideways to the right without crossing the feet.",
        "A person takes a rightward side step while keeping the feet uncrossed.",
        "A person moves to the right with a sideways step.",
    ),
    text_parts=("action", "left_leg", "right_leg"),
    frame_bounds=(20, 40),
)
