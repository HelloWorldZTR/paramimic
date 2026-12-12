"""Right straight-punch event discovery and admission for generated motion."""

import numpy as np
from scipy.signal import find_peaks

from paramimic.geometry.skeleton import (
    LEFT_ELBOW,
    LEFT_SHOULDER,
    LEFT_WRIST,
    PELVIS,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)
from paramimic.synthesize.common.signals import (
    FOOT_INDICES,
    foot_xy_excursion,
    hip_axes,
    joint_angle_deg,
    overlaps,
    root_xy_excursion,
    torso_tilt,
)

POLICY = {
    "minimum_forward_extension_m": 0.16,
    "minimum_forward_reach_m": 0.28,
    "minimum_extended_elbow_deg": 125.0,
    "maximum_root_excursion_m": 0.40,
    "maximum_foot_excursion_m": 0.35,
    "maximum_foot_height_range_m": 0.18,
    "maximum_root_height_range_m": 0.20,
    "maximum_torso_tilt_rad": 0.65,
    "minimum_forward_speed_fraction": 0.60,
    "minimum_right_left_speed_ratio": 1.1,
    "context_left_punch_min_speed_m_s": 1.0,
    "context_left_punch_min_extension_m": 0.16,
    "context_left_punch_min_elbow_deg": 135.0,
}


def smooth_binomial(values):
    return 0.25 * values[:-2] + 0.5 * values[1:-1] + 0.25 * values[2:]


def punch_signals(positions):
    _, forward_xy, _ = hip_axes(positions)
    forward = np.concatenate(
        [forward_xy, np.zeros((len(positions), 1), dtype=forward_xy.dtype)], axis=-1
    )
    right_relative = positions[:, RIGHT_WRIST] - positions[:, RIGHT_SHOULDER]
    left_relative = positions[:, LEFT_WRIST] - positions[:, LEFT_SHOULDER]
    right_smoothed = smooth_binomial(right_relative)
    left_smoothed = smooth_binomial(left_relative)
    relative_velocity = (right_smoothed[2:] - right_smoothed[:-2]) * 10
    left_velocity = (left_smoothed[2:] - left_smoothed[:-2]) * 10
    return {
        "forward_speed": (relative_velocity * forward[2:-2]).sum(axis=-1),
        "relative_speed": np.linalg.norm(relative_velocity, axis=-1),
        "left_speed": np.linalg.norm(left_velocity, axis=-1),
        "forward_reach": (right_relative * forward).sum(axis=-1),
        "elbow": joint_angle_deg(positions, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    }


def left_punch_events(positions):
    """Detect left-arm straight punches without altering the source motion."""
    swapped = positions.copy()
    swapped[:, [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]] = positions[
        :, [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST]
    ]
    swapped[:, [LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST]] = positions[
        :, [RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]
    ]
    measured = punch_signals(swapped)
    events = []
    for speed_index in find_peaks(
        measured["forward_speed"],
        height=POLICY["context_left_punch_min_speed_m_s"],
        prominence=0.5,
        distance=10,
    )[0]:
        peak_frame_index = int(speed_index + 2)
        stop = min(len(positions), peak_frame_index + 9)
        reach = measured["forward_reach"]
        target = peak_frame_index + int(np.argmax(reach[peak_frame_index:stop]))
        extension = float(
            reach[peak_frame_index:stop].max()
            - reach[max(0, peak_frame_index - 10) : peak_frame_index + 1].min()
        )
        if (
            extension > POLICY["context_left_punch_min_extension_m"]
            and measured["elbow"][target] > POLICY["context_left_punch_min_elbow_deg"]
        ):
            events.append(
                {
                    "frame": peak_frame_index,
                    "speed_m_s": float(measured["forward_speed"][speed_index]),
                    "extension_m": extension,
                    "elbow_deg": float(measured["elbow"][target]),
                }
            )
    return events


def check_clip(positions, peak_frame):
    """Validate amplitude, isolation, and posture around the right-punch peak."""
    measured = punch_signals(positions)
    peak_speed_index = peak_frame - 2
    reach = measured["forward_reach"]
    future = slice(peak_frame, min(len(positions), peak_frame + 9))
    past = slice(max(0, peak_frame - 12), peak_frame + 1)
    target = int(peak_frame + np.argmax(reach[future]))
    metrics = {
        "forward_speed_m_s": float(measured["forward_speed"][peak_speed_index]),
        "forward_speed_fraction": float(
            measured["forward_speed"][peak_speed_index]
            / max(measured["relative_speed"][peak_speed_index], 1e-8)
        ),
        "forward_extension_m": float(reach[future].max() - reach[past].min()),
        "extended_forward_reach_m": float(reach[target]),
        "extended_elbow_deg": float(measured["elbow"][target]),
        "right_left_speed_ratio": float(
            measured["relative_speed"][peak_speed_index]
            / max(
                measured["left_speed"][
                    max(0, peak_speed_index - 2) : peak_speed_index + 3
                ].max(),
                0.05,
            )
        ),
        "root_excursion_m": root_xy_excursion(positions),
        "foot_excursion_m": foot_xy_excursion(positions),
        "foot_height_range_m": float(
            np.ptp(positions[:, FOOT_INDICES, 2], axis=0).max()
        ),
        "root_height_range_m": float(np.ptp(positions[:, PELVIS, 2])),
        "max_torso_tilt_rad": float(torso_tilt(positions).max()),
        "elbow_extension_deg": float(
            measured["elbow"][target] - measured["elbow"][past].min()
        ),
        "left_punches_in_context": left_punch_events(positions),
    }
    reasons = []
    if metrics["left_punches_in_context"]:
        reasons.append("left_straight_punch_inside_training_crop")
    for metric, bound in (
        ("forward_speed_fraction", "minimum_forward_speed_fraction"),
        ("forward_extension_m", "minimum_forward_extension_m"),
        ("extended_forward_reach_m", "minimum_forward_reach_m"),
        ("extended_elbow_deg", "minimum_extended_elbow_deg"),
        ("right_left_speed_ratio", "minimum_right_left_speed_ratio"),
    ):
        if metrics[metric] < POLICY[bound]:
            reasons.append(metric + "_below_limit")
    for metric, bound in (
        ("root_excursion_m", "maximum_root_excursion_m"),
        ("foot_excursion_m", "maximum_foot_excursion_m"),
        ("foot_height_range_m", "maximum_foot_height_range_m"),
        ("root_height_range_m", "maximum_root_height_range_m"),
        ("max_torso_tilt_rad", "maximum_torso_tilt_rad"),
    ):
        if metrics[metric] > POLICY[bound]:
            reasons.append(metric + "_above_limit")
    if metrics["elbow_extension_deg"] < 15.0:
        reasons.append("insufficient_elbow_extension")
    return metrics, reasons


def select(selection):
    measured = punch_signals(selection.positions)
    peaks = (
        find_peaks(measured["forward_speed"], height=0.25, prominence=0.20, distance=8)[0]
        + 2
    )
    clip_length = selection.task.frame_bounds[0]
    occupied = []
    for peak in peaks:
        peak_frame = int(peak)
        for peak_offset in (20, 16, 24, 28):
            start = peak_frame - peak_offset
            stop = start + clip_length
            if start < 0 or stop > len(selection.positions):
                continue
            if overlaps(start, stop, occupied, fraction=0.5):
                continue
            _, reasons = check_clip(selection.positions[start:stop], peak_offset)
            if not reasons:
                occupied.append((start, stop))
                selection.emit(start, stop, metadata={"local_peak_frame": peak_offset})
                break


def check(positions, policy, metadata):
    return check_clip(positions, metadata["local_peak_frame"])
