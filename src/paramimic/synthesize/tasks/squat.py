"""Complete standing-bounded squat cycle selection and validation."""

import numpy as np

from paramimic.geometry.skeleton import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    PELVIS,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
)
from paramimic.synthesize.common.signals import (
    foot_xy_excursion,
    hip_axes,
    joint_angle_deg,
    root_xy_excursion,
    runs,
    torso_tilt,
)

UPPER_LIMITS = {
    "endpoint_torso_max_deg": 25.0,
    "endpoint_height_range_m": 0.025,
    "return_height_error_m": 0.045,
    "bottom_knee_max_deg": 145.0,
    "bottom_knee_asymmetry_deg": 30.0,
    "root_excursion_m": 0.15,
    "foot_excursion_m": 0.12,
    "foot_height_range_m": 0.065,
    "torso_max_deg": 55.0,
    "heading_span_deg": 15.0,
    "descent_backtracking_m": 0.06,
    "ascent_backtracking_m": 0.06,
}
LOWER_LIMITS = {
    "start_knee_min_deg": 155.0,
    "end_knee_min_deg": 155.0,
    "knee_flexion_min_deg": 20.0,
}


def pose_signals(positions):
    left_knee = joint_angle_deg(positions, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE)
    right_knee = joint_angle_deg(positions, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE)
    return np.stack([left_knee, right_knee], axis=-1), np.rad2deg(torso_tilt(positions))


def check_clip(positions):
    """Validate complete standing-descent-ascent-standing squat cycle."""
    if not 40 <= len(positions) <= 120:
        return {}, ["invalid_squat_frame_count"]
    height = positions[:, PELVIS, 2]
    knees, tilt = pose_signals(positions)
    smoothed = np.convolve(height, np.ones(5) / 5, mode="valid")
    trough = int(smoothed.argmin())
    baseline = float(height[:5].mean())
    _, _, heading = hip_axes(positions)
    metrics = {
        "depth_m": baseline - float(smoothed[trough]),
        "start_knee_min_deg": float(knees[:5].min()),
        "end_knee_min_deg": float(knees[-5:].min()),
        "endpoint_torso_max_deg": float(max(tilt[:5].max(), tilt[-5:].max())),
        "endpoint_height_range_m": float(max(np.ptp(height[:5]), np.ptp(height[-5:]))),
        "return_height_error_m": abs(baseline - float(height[-5:].mean())),
        "bottom_knee_max_deg": float(knees[trough : trough + 5].mean(axis=0).max()),
        "knee_flexion_min_deg": float(
            (knees[:5].mean(axis=0) - knees[trough : trough + 5].mean(axis=0)).min()
        ),
        "bottom_knee_asymmetry_deg": float(
            np.ptp(knees[trough : trough + 5].mean(axis=0))
        ),
        "root_excursion_m": root_xy_excursion(positions),
        "foot_excursion_m": foot_xy_excursion(positions, (LEFT_ANKLE, RIGHT_ANKLE)),
        "foot_height_range_m": float(
            np.ptp(positions[:, [LEFT_ANKLE, RIGHT_ANKLE], 2], axis=0).max()
        ),
        "torso_max_deg": float(tilt.max()),
        "heading_span_deg": float(np.rad2deg(np.ptp(heading))),
        "descent_backtracking_m": float(
            np.maximum(np.diff(smoothed[: trough + 1]), 0).sum()
        ),
        "ascent_backtracking_m": float(
            np.maximum(-np.diff(smoothed[trough:]), 0).sum()
        ),
        "trough_frame": trough + 2,
    }
    reasons = [name for name, limit in UPPER_LIMITS.items() if metrics[name] > limit]
    reasons.extend(
        name for name, limit in LOWER_LIMITS.items() if metrics[name] < limit
    )
    if not 0.08 <= metrics["depth_m"] <= 0.70:
        reasons.append("depth_outside_admission")
    if not 7 <= metrics["trough_frame"] <= len(positions) - 8:
        reasons.append("missing_descent_or_ascent")
    return metrics, reasons


def select(selection):
    knees, tilt = pose_signals(selection.positions)
    standing_runs = [
        interval
        for interval in runs((knees.min(axis=-1) >= 155) & (tilt <= 25))
        if interval[1] - interval[0] >= 5
    ]
    previous_stop = 0
    for earlier, later in zip(standing_runs[:-1], standing_runs[1:]):
        start, stop = earlier[1] - 5, later[0] + 5
        # Expand only inside observed standing runs; never pad artificial frames.
        while stop - start < 40 and (
            start > max(earlier[0], previous_stop) or stop < later[1]
        ):
            if start > max(earlier[0], previous_stop):
                start -= 1
            if stop - start < 40 and stop < later[1]:
                stop += 1
        start = max(start, previous_stop)
        _, reasons = check_clip(selection.positions[start:stop])
        if not reasons:
            selection.emit(start, stop)
            previous_stop = stop


def check(positions, policy, metadata):
    return check_clip(positions)
