"""Rightward sidestep open/close cycle discovery and validation."""

import numpy as np
from scipy.ndimage import binary_closing, uniform_filter1d
from scipy.signal import find_peaks

from paramimic.geometry.skeleton import HUMAN_FPS, LEFT_ANKLE, PELVIS, RIGHT_ANKLE
from paramimic.synthesize.common.signals import hip_axes, runs
from paramimic.synthesize.selection import recover_validated_window


def sidestep_signals(positions):
    lateral, forward, heading = hip_axes(positions)
    velocity = np.gradient(positions[:, PELVIS, :2], axis=0) * HUMAN_FPS
    return {
        "lateral_velocity": (velocity * lateral).sum(axis=1),
        "forward_velocity": (velocity * forward).sum(axis=1),
        "ankle_separation": (
            (positions[:, LEFT_ANKLE, :2] - positions[:, RIGHT_ANKLE, :2]) * lateral
        ).sum(axis=1),
        "heading": heading,
    }


def propose_windows(positions, rules):
    """Find rightward open/close lateral stepping cycles."""
    signals = sidestep_signals(positions)
    # Rightward travel corresponds to negative left-lateral velocity.
    rightward = uniform_filter1d(
        -signals["lateral_velocity"], rules.velocity_smoothing_frames
    )
    forward = uniform_filter1d(
        signals["forward_velocity"], rules.velocity_smoothing_frames
    )
    active = (
        (rightward > rules.minimum_lateral_speed_m_s)
        & (
            np.abs(forward)
            < np.maximum(0.1, rules.maximum_forward_speed_ratio * rightward)
        )
        & (signals["ankle_separation"] > rules.minimum_ankle_separation_m)
    )
    active = binary_closing(active, structure=np.ones(rules.maximum_gap_frames))
    candidates = [
        (start, stop)
        for start, stop in runs(active)
        if stop - start >= 20
        and -np.sum(signals["lateral_velocity"][start:stop]) / HUMAN_FPS
        >= rules.minimum_event_displacement_m
    ]
    windows = []
    for start, stop in candidates:
        closures = (
            find_peaks(
                -signals["ankle_separation"][start:stop],
                prominence=rules.closure_prominence_m,
                distance=rules.closure_distance_frames,
            )[0]
            + start
        ).tolist()
        boundaries = sorted(set([start, *closures, stop - 1]))
        windows.extend(
            (begin, end + 1) for begin, end in zip(boundaries[:-1], boundaries[1:])
        )
    return windows


def check_clip(positions, rules):
    """Validate rightward lateral travel and uncrossed open/close foot cycle."""
    signals = sidestep_signals(positions)
    root = positions[:, PELVIS]
    lateral = root[:, 1] - root[0, 1]
    forward = root[:, 0] - root[0, 0]
    directed = -lateral
    increments = np.diff(directed)
    total_path = np.abs(increments).sum()
    separation = signals["ankle_separation"]
    metrics = {
        "signed_endpoint_lateral_m": float(lateral[-1]),
        "directed_distance_m": float(directed[-1]),
        "forward_excursion_m": float(np.abs(forward).max()),
        "heading_change_rad": float(np.ptp(signals["heading"])),
        "reverse_fraction": float(
            -np.minimum(increments, 0).sum() / max(total_path, 1e-8)
        ),
        "minimum_ankle_separation_m": float(separation.min()),
        "opening_excursion_m": float(
            separation.max() - max(separation[0], separation[-1])
        ),
        "initial_ankle_separation_m": float(separation[0]),
        "final_ankle_separation_m": float(separation[-1]),
        "left_ankle_lift_m": float(np.ptp(positions[:, LEFT_ANKLE, 2])),
        "right_ankle_lift_m": float(np.ptp(positions[:, RIGHT_ANKLE, 2])),
        "forward_to_lateral_ratio": float(
            np.abs(forward).max() / max(directed[-1], 1e-8)
        ),
    }
    failures = []
    if metrics["directed_distance_m"] < rules.minimum_clip_travel_m:
        failures.append("wrong_direction_or_too_little_lateral_travel")
    if metrics["forward_to_lateral_ratio"] > rules.maximum_forward_excursion_ratio:
        failures.append("excess_forward_backward_travel")
    if metrics["heading_change_rad"] > rules.maximum_heading_change_rad:
        failures.append("turning_instead_of_sidestep")
    if metrics["reverse_fraction"] > rules.maximum_reverse_fraction:
        failures.append("mixed_lateral_directions")
    if metrics["minimum_ankle_separation_m"] < rules.minimum_ankle_separation_m:
        failures.append("crossing_feet")
    if metrics["opening_excursion_m"] < rules.minimum_opening_excursion_m:
        failures.append("no_open_close_lateral_step")
    if max(separation[0], separation[-1]) > rules.maximum_endpoint_ankle_separation_m:
        failures.append("incomplete_open_close_cycle")
    if (
        max(metrics["left_ankle_lift_m"], metrics["right_ankle_lift_m"])
        > rules.maximum_ankle_lift_m
    ):
        failures.append("high_leg_or_hopping_motion")
    return metrics, failures


def select(selection):
    rules = selection.policy.rules
    for start, stop in propose_windows(selection.positions, rules):
        if rules.minimum_clip_frames <= stop - start <= rules.maximum_clip_frames:
            selection.emit(start, stop)
    recover_validated_window(selection)


def check(positions, policy, metadata):
    return check_clip(positions, policy.rules)
