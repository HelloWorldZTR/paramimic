"""Generated straight backward walking window selection and validation."""

from paramimic.synthesize.common.locomotion import (
    check_walking_clip,
    select_walking_windows,
)


def select(selection):
    for start, stop, _ in select_walking_windows(
        selection.positions, selection.policy.rules, direction=-1
    ):
        selection.emit(start, stop)


def check(positions, policy, metadata):
    metrics, reasons = check_walking_clip(positions, policy.rules, direction=-1)
    metrics["minimum_backward_speed_m_s"] = metrics.pop("minimum_forward_speed_m_s")
    metrics["maximum_backward_direction_error_deg"] = metrics.pop(
        "maximum_forward_direction_error_deg"
    )
    return metrics, [reason.replace("forward", "backward") for reason in reasons]
