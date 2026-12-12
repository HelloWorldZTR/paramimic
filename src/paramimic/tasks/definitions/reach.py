"""Right wrist XYZ target relative to initial pelvis and heading; final five-frame mean."""

from paramimic.geometry.skeleton import RIGHT_WRIST, initial_root_coordinates

from ..task import Task


def measure(positions):
    return initial_root_coordinates(positions, RIGHT_WRIST)[:, -5:].mean(1)


TASK = Task(
    "reach",
    "Right wrist reaches and holds an XYZ target; bent elbows allowed. Coordinates relative to initial pelvis and heading; final five-frame mean.",
    "m",
    ((-0.12, 0.64), (-0.70, 0.33), (-0.19, 0.94)),
    measure,
    prompts=(
        "A person stands, reaches the right hand to a target and holds it there.",
        "A standing person moves the right hand to a target position and holds it.",
        "A person reaches toward a target with the right hand while standing and keeps the hand there.",
    ),
    text_parts=("action", "right_arm"),
    frame_bounds=(15, 60),
)
