"""Two-foot vertical jump and landing; pelvis rise above the initial frame."""

from ..task import Task


def measure(positions):
    height = positions[:, :, 0, 2]
    return height.amax(1) - height[:, 0]


TASK = Task(
    "jump",
    "Two-foot vertical jump and landing; pelvis rise above the initial frame.",
    "m",
    ((0.13, 0.51),),
    measure,
    prompts=(
        "A person jumps vertically with both feet and lands in place.",
        "A person jumps straight up from both feet and lands at the same spot.",
        "A person performs a two-foot vertical jump and returns to the ground.",
    ),
    text_parts=("action", "left_leg", "right_leg"),
    frame_bounds=(16, 80),
)
