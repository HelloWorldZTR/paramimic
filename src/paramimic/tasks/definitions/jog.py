"""Straight forward running; horizontal pelvis path length divided by duration."""

from ..task import Task, path_speed

measure = path_speed


TASK = Task(
    "jog",
    "Straight forward running; horizontal pelvis path length divided by duration.",
    "m/s",
    ((1.16, 3.64),),
    measure,
    prompts=(
        "A person runs forward along a straight line without turning.",
        "A person takes forward running steps on a straight path.",
        "A person runs straight ahead on level ground.",
    ),
    text_parts=("action", "left_leg", "right_leg"),
    frame_bounds=(40, 100),
)
