"""Running in place; mean peak ankle lift above each foot's P5 support height."""

import torch

from ..task import Task


def measure(positions):
    feet = positions[:, :, [7, 8], 2]
    baseline = torch.quantile(feet, 0.05, dim=1, keepdim=True)
    return (feet - baseline).amax(1).mean(1)


TASK = Task(
    "march",
    "Running in place; mean peak ankle lift above each foot's P5 support height.",
    "m",
    ((0.14, 0.49),),
    measure,
    prompts=(
        "A person runs in place with alternating steps and stays at the same location.",
        "A person alternates running steps on the spot without travelling.",
        "A person stays in one place while running with alternating foot lifts.",
    ),
    text_parts=("action", "left_leg", "right_leg"),
    frame_bounds=(40, 100),
)
