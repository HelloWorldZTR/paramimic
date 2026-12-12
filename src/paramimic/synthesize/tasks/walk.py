"""Generated straight forward walking window selection and validation."""

from paramimic.synthesize.common.locomotion import (
    check_walking_clip,
    select_walking_windows,
)


def select(selection):
    for start, stop, _ in select_walking_windows(
        selection.positions, selection.policy.rules, direction=1
    ):
        selection.emit(start, stop)


def check(positions, policy, metadata):
    return check_walking_clip(positions, policy.rules, direction=1)
