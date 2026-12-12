"""Scalar right-ankle forward excursion in the fixed initial pelvis/heading frame."""

from paramimic.geometry.skeleton import RIGHT_ANKLE, initial_root_coordinates

from ..task import Task


def measure(positions):
    """Measure peak forward gain from the first ankle position, retaining root motion."""
    forward = initial_root_coordinates(positions, RIGHT_ANKLE)[..., 0]
    return forward.amax(1) - forward[:, 0]


TASK = Task(
    "kick",
    "Right forward kick; peak right-ankle forward gain from its starting position in the fixed initial pelvis/heading frame, including body translation.",
    "m",
    ((0.46, 1.14),),
    measure,
    prompts=(
        "A person stands and kicks forward with the right leg.",
        "A standing person performs a forward kick with the right foot.",
        "A person kicks the right leg forward from a standing position.",
    ),
    text_parts=("action", "right_leg"),
    frame_bounds=(17, 65),
)
