"""Straight forward walking; horizontal pelvis path length divided by duration."""

from ..task import Task, path_speed

measure = path_speed


TASK = Task(
    "walk",
    "Straight forward walking; horizontal pelvis path length divided by duration.",
    "m/s",
    ((0.48, 1.88),),
    measure,
    prompts=(
        "A person walks forward along a straight level path.",
        "A person takes forward walking steps in a straight line.",
        "A person walks straight ahead on level ground.",
    ),
    text_parts=("action", "left_leg", "right_leg"),
    frame_bounds=(40, 120),
)
