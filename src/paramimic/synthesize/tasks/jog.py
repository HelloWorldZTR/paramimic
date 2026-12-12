"""Straight forward running admission using the shared running classifier."""

from paramimic.synthesize.common.locomotion import (
    classify_running_clip,
    select_running_task,
    straight_metrics,
)


def select(selection):
    select_running_task(selection)


def check(positions, policy, metadata):
    task_name, metrics, reasons = classify_running_clip(positions, policy.rules)
    if task_name != "jog":
        reasons.append("generated_task_mismatch")
    straight, failures = straight_metrics(positions, policy.straight)
    metrics["straight"] = straight
    return metrics, reasons + failures
