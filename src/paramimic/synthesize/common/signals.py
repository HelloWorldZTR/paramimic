"""Shared NumPy kinematic primitives and window utilities for synthetic selection."""

import numpy as np

from paramimic.geometry.skeleton import (
    HUMAN_FPS,
    LEFT_ANKLE,
    LEFT_FOOT,
    LEFT_HIP,
    LEFT_SHOULDER,
    PELVIS,
    RIGHT_ANKLE,
    RIGHT_FOOT,
    RIGHT_HIP,
    RIGHT_SHOULDER,
)

FOOT_INDICES = [LEFT_ANKLE, RIGHT_ANKLE, LEFT_FOOT, RIGHT_FOOT]


def runs(mask):
    """Return contiguous (start, stop) index spans where a boolean mask is True."""
    changes = np.diff(np.pad(np.asarray(mask, dtype=int), (1, 1)))
    return [
        (int(start), int(stop))
        for start, stop in zip(
            np.flatnonzero(changes == 1), np.flatnonzero(changes == -1)
        )
    ]


def overlaps(start, stop, intervals, fraction=0.0):
    """Return True when [start, stop) overlaps any prior interval.

    When ``fraction == 0.0``, any positive intersection counts as overlap.
    Otherwise overlap requires intersection / min_length >= fraction.
    """
    length = stop - start
    for previous_start, previous_stop in intervals:
        shared = min(stop, previous_stop) - max(start, previous_start)
        if shared <= 0:
            continue
        if fraction <= 0.0:
            return True
        if shared / min(length, previous_stop - previous_start) >= fraction:
            return True
    return False


def hip_axes(positions):
    """Return unit left-lateral XY, forward XY, and unwrapped forward heading (rad)."""
    lateral = np.asarray(
        positions[:, LEFT_HIP, :2] - positions[:, RIGHT_HIP, :2], dtype=np.float64
    )
    lateral_unit = lateral / np.maximum(
        np.linalg.norm(lateral, axis=-1, keepdims=True), 1e-8
    )
    forward_unit = np.stack([lateral_unit[:, 1], -lateral_unit[:, 0]], axis=-1)
    heading = np.unwrap(np.arctan2(forward_unit[:, 1], forward_unit[:, 0]))
    return lateral_unit, forward_unit, heading


def foot_heights(positions):
    """Return lower of ankle and toe Z height (m) for (left, right) feet."""
    return np.minimum(
        positions[:, [LEFT_ANKLE, RIGHT_ANKLE], 2],
        positions[:, [LEFT_FOOT, RIGHT_FOOT], 2],
    )


def torso_tilt(positions):
    """Return torso tilt angle from vertical +Z in radians for each frame."""
    shoulders = (positions[:, LEFT_SHOULDER] + positions[:, RIGHT_SHOULDER]) / 2
    torso = shoulders - positions[:, PELVIS]
    return np.arctan2(np.linalg.norm(torso[:, :2], axis=-1), torso[:, 2])


def joint_angle_deg(positions, first_index, vertex_index, second_index):
    """Return interior angle in degrees at ``vertex_index``."""
    first_segment = positions[:, first_index] - positions[:, vertex_index]
    second_segment = positions[:, second_index] - positions[:, vertex_index]
    denominator = np.maximum(
        np.linalg.norm(first_segment, axis=-1)
        * np.linalg.norm(second_segment, axis=-1),
        1e-8,
    )
    cosine = (first_segment * second_segment).sum(axis=-1) / denominator
    return np.rad2deg(np.arccos(np.clip(cosine, -1.0, 1.0)))


def root_xy_excursion(positions):
    """Return maximum horizontal root excursion (m) from frame 0."""
    root_xy = positions[:, PELVIS, :2]
    return float(np.linalg.norm(root_xy - root_xy[:1], axis=-1).max())


def foot_xy_excursion(positions, indices=FOOT_INDICES):
    """Return maximum horizontal excursion (m) across the given foot joints from frame 0."""
    feet_xy = positions[:, indices, :2]
    return float(np.linalg.norm(feet_xy - feet_xy[:1], axis=-1).max())


def select_greedy_windows(
    positions, mask, minimum_frames, maximum_frames, search_stride, validator
):
    """Select longest nonoverlapping windows passing ``validator(crop)`` inside active runs."""
    selected = []
    for run_start, run_stop in runs(mask):
        start = run_start
        while run_stop - start >= minimum_frames:
            maximum = min(maximum_frames, run_stop - start)
            lengths = sorted(
                {maximum, minimum_frames}
                | set(range(minimum_frames, maximum, search_stride)),
                reverse=True,
            )
            for length in lengths:
                stop = start + length
                metrics, reasons = validator(positions[start:stop])
                if not reasons:
                    selected.append((start, stop, metrics))
                    start = stop
                    break
            else:
                start += search_stride
    return selected


__all__ = [
    "FOOT_INDICES",
    "HUMAN_FPS",
    "foot_heights",
    "foot_xy_excursion",
    "hip_axes",
    "joint_angle_deg",
    "overlaps",
    "root_xy_excursion",
    "runs",
    "select_greedy_windows",
    "torso_tilt",
]
