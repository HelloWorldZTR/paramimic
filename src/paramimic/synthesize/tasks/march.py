"""Running-in-place admission using the shared running classifier."""

from paramimic.synthesize.common.locomotion import (
    classify_running_clip,
    select_running_task,
)


def select(selection):
    select_running_task(selection)


def check(positions, policy, metadata):
    task_name, metrics, reasons = classify_running_clip(positions, policy.rules)
    if task_name != "march":
        reasons.append("generated_task_mismatch")
    return metrics, reasons
