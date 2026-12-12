"""Standing-squat-standing cycle; pelvis drop from initial standing to lowest five-frame mean."""

from paramimic.geometry.skeleton import PELVIS

from ..task import Task


def measure(positions):
    height = positions[:, :, PELVIS, 2]
    smoothed = height.unfold(1, 5, 1).mean(-1)
    return height[:, :5].mean(1) - smoothed.amin(1)


TASK = Task(
    "squat",
    "Standing-squat-standing cycle; pelvis drop from initial standing to lowest five-frame mean.",
    "m",
    ((0.31, 0.64),),
    measure,
    prompts=(
        "A person stands upright, squats with both feet planted, then stands upright again.",
        "A standing person lowers into a squat and rises back to standing.",
        "A person bends the knees into a squat with planted feet and returns upright.",
    ),
    text_parts=("action", "left_leg", "right_leg"),
    frame_bounds=(16, 120),
)
