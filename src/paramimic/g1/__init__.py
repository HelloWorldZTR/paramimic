"""Unified Unitree G1 specification, MuJoCo geometry, and reference trajectories."""

from .spec import (
    ACTION_SCALE,
    ARMATURE,
    CONTROL_TIMESTEP,
    DEFAULT_POSITIONS,
    DERIVATIVE,
    EFFORT_LIMITS,
    ENDPOINT_NAMES,
    FOOT_BODY_NAMES,
    HUMAN_JOINT_BODIES,
    JOINT_NAMES,
    PROPORTIONAL,
    REFERENCE_FPS,
    TRACKED_BODY_NAMES,
    control_substeps,
)

_REFERENCE_EXPORTS = frozenset(
    {
        "RobotReference",
        "aligned_human_positions",
        "load_reference",
        "resample_reference",
        "write_reference",
    }
)


def __getattr__(name: str):
    if name in _REFERENCE_EXPORTS:
        from . import reference

        return getattr(reference, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ACTION_SCALE",
    "ARMATURE",
    "CONTROL_TIMESTEP",
    "DEFAULT_POSITIONS",
    "DERIVATIVE",
    "EFFORT_LIMITS",
    "ENDPOINT_NAMES",
    "FOOT_BODY_NAMES",
    "HUMAN_JOINT_BODIES",
    "JOINT_NAMES",
    "PROPORTIONAL",
    "REFERENCE_FPS",
    "RobotReference",
    "TRACKED_BODY_NAMES",
    "aligned_human_positions",
    "control_substeps",
    "load_reference",
    "resample_reference",
    "write_reference",
]
