"""The single task order used by data, controllers and evaluation."""

from importlib import import_module

TASK_NAMES = [
    "strike",
    "wave",
    "turn",
    "sidestep",
    "back_walk",
    "kick",
    "jump",
    "walk",
    "squat",
    "bow",
    "march",
    "jog",
    "reach",
]
TASKS = {
    name: import_module(f".definitions.{name}", __package__).TASK for name in TASK_NAMES
}


def get_task(name):
    return TASKS[name]
