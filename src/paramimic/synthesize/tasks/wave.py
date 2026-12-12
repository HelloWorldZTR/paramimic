"""Stationary right-arm greeting-wave discovery and admission."""

import numpy as np
from scipy.signal import find_peaks

from paramimic.geometry.skeleton import (
    HEAD,
    HUMAN_FPS,
    LEFT_ANKLE,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    NECK,
    PELVIS,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    SPINE1,
    SPINE2,
    SPINE3,
)
from paramimic.synthesize.common.signals import (
    FOOT_INDICES,
    overlaps,
    root_xy_excursion,
    torso_tilt,
)

WAVE_RAISED_HEIGHT_M = 0.20
MINIMUM_UPRIGHT_FRACTION = 0.80
MINIMUM_SHOULDER_HEIGHT_FRACTION = 0.90
MINIMUM_FOREARM_VERTICAL_COSINE = 0.50
SHOULDER_HEIGHT_TOLERANCE_M = 0.05

STABILITY_LIMITS = {
    "root_xy_excursion_m": 0.045,
    "root_height_range_m": 0.015,
    "root_mean_speed_m_s": 0.35,
    "support_foot_excursion_m": 0.035,
    "lower_body_speed_p90_m_s": 0.09,
    "body_jitter_p90_m": 0.003,
    "max_torso_tilt_rad": 0.60,
    "wrist_height_range_m": 0.20,
    "cycle_height_drift_m": 0.045,
    "cycle_height_drop_m": 0.035,
}
LOWER_BODY_INDICES = [PELVIS, LEFT_KNEE, RIGHT_KNEE, *FOOT_INDICES]
BODY_JITTER_INDICES = [
    PELVIS,
    SPINE1,
    SPINE2,
    SPINE3,
    NECK,
    HEAD,
    LEFT_KNEE,
    RIGHT_KNEE,
    LEFT_ANKLE,
    RIGHT_ANKLE,
]


def arm_signals(positions):
    """Project left and right wrists into the shoulder-centered body frame."""
    lateral = positions[:, LEFT_SHOULDER] - positions[:, RIGHT_SHOULDER]
    lateral = lateral / np.maximum(
        np.linalg.norm(lateral, axis=-1, keepdims=True), 1e-8
    )
    forward = np.stack([lateral[:, 1], -lateral[:, 0], np.zeros(len(lateral))], axis=-1)
    center = (positions[:, LEFT_SHOULDER] + positions[:, RIGHT_SHOULDER]) / 2
    result = {}
    for name, wrist in (("left", LEFT_WRIST), ("right", RIGHT_WRIST)):
        relative = positions[:, wrist] - center
        coordinates = np.stack(
            [
                (relative * lateral).sum(axis=-1),
                (relative * forward).sum(axis=-1),
                relative[:, 2],
            ],
            axis=-1,
        )
        result[name] = {
            "coordinates": coordinates,
            "raised": positions[:, wrist, 2] - positions[:, PELVIS, 2]
            > WAVE_RAISED_HEIGHT_M,
        }
    return result


def check_clip(positions):
    """Validate upright right-hand greeting wave with stationary lower body."""
    root = positions[:, PELVIS]
    feet = positions[:, FOOT_INDICES]
    root_excursion = root_xy_excursion(positions)
    support_foot_excursion = float(np.linalg.norm(feet - feet[:1], axis=-1).max())
    if (
        root_excursion > STABILITY_LIMITS["root_xy_excursion_m"]
        or support_foot_excursion > STABILITY_LIMITS["support_foot_excursion_m"]
    ):
        return {}, ["root_or_foot_motion"]

    forearm = positions[:, RIGHT_WRIST] - positions[:, RIGHT_ELBOW]
    vertical_cosine = forearm[:, 2] / np.maximum(
        np.linalg.norm(forearm, axis=-1), 1e-8
    )
    upright_fraction = float(
        (vertical_cosine >= MINIMUM_FOREARM_VERTICAL_COSINE).mean()
    )
    near_shoulder_fraction = float(
        (
            positions[:, RIGHT_WRIST, 2]
            >= positions[:, RIGHT_SHOULDER, 2] - SHOULDER_HEIGHT_TOLERANCE_M
        ).mean()
    )
    reasons = []
    if upright_fraction < MINIMUM_UPRIGHT_FRACTION:
        reasons.append("forearm_not_upright_greeting_wave")
    if near_shoulder_fraction < MINIMUM_SHOULDER_HEIGHT_FRACTION:
        reasons.append("low_wrist_sweep_or_beckoning_gesture")
    if reasons:
        return {}, reasons

    arms = arm_signals(positions)
    right_coordinates = arms["right"]["coordinates"]
    right_lateral = right_coordinates[:, 0]
    right_smooth = np.convolve(
        np.pad(right_lateral, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid"
    )
    maxima = find_peaks(right_smooth, prominence=0.04, distance=4)[0]
    minima = find_peaks(-right_smooth, prominence=0.04, distance=4)[0]
    extrema = maxima if len(maxima) >= len(minima) else minima
    cycle_heights = [
        float(np.median(right_coordinates[begin : end + 1, 2]))
        for begin, end in zip(extrema[:-1], extrema[1:])
    ]

    lower = positions[:, LOWER_BODY_INDICES]
    body = positions[:, BODY_JITTER_INDICES]
    smoothed_body = np.stack(
        [np.mean(body[offset : offset + 5], axis=0) for offset in range(len(body) - 4)]
    )
    jitter = np.linalg.norm(body[2:-2] - smoothed_body, axis=-1)
    stability = {
        "root_xy_excursion_m": root_excursion,
        "root_height_range_m": float(np.ptp(root[:, 2])),
        "root_mean_speed_m_s": float(
            np.linalg.norm(np.diff(root[:, :2], axis=0), axis=-1).mean() * HUMAN_FPS
        ),
        "support_foot_excursion_m": support_foot_excursion,
        "lower_body_speed_p90_m_s": float(
            np.quantile(
                np.linalg.norm(np.diff(lower, axis=0), axis=-1) * HUMAN_FPS, 0.9
            )
        ),
        "body_jitter_p90_m": float(np.quantile(jitter, 0.9)),
        "max_torso_tilt_rad": float(torso_tilt(positions).max()),
        "wrist_height_range_m": float(
            np.ptp(np.quantile(right_coordinates[:, 2], [0.05, 0.95]))
        ),
        "complete_cycles": len(cycle_heights),
        "cycle_height_drift_m": (
            float(np.ptp(cycle_heights)) if len(cycle_heights) > 1 else None
        ),
        "cycle_height_drop_m": (
            max(0.0, cycle_heights[0] - cycle_heights[-1])
            if len(cycle_heights) > 1
            else None
        ),
    }
    reasons = [
        name + "_above_limit"
        for name, limit in STABILITY_LIMITS.items()
        if stability[name] is not None and stability[name] > limit
    ]
    if stability["complete_cycles"] < 2:
        reasons.append("insufficient_cycles_to_verify_height_stability")

    right_raised_fraction = float(arms["right"]["raised"].mean())
    right_half_range = float(np.ptp(np.quantile(right_lateral, [0.05, 0.95])) / 2)
    right_reversals = len(maxima) + len(minima)
    left_coordinates = arms["left"]["coordinates"]
    left_raised_fraction = float(arms["left"]["raised"].mean())
    left_excursion = float(
        np.linalg.norm(left_coordinates - left_coordinates[:1], axis=-1).max()
    )
    if right_raised_fraction < 0.95:
        reasons.append("raise_lower_transition_in_wave_crop")
    if (
        right_half_range < 0.03
        or right_reversals < 2
        or left_raised_fraction > 0.10
        or left_excursion > 0.18
    ):
        reasons.append("not_isolated_right_wave")

    metrics = {
        "lateral_half_range_m": right_half_range,
        "complete_periods": len(cycle_heights),
        "right_raised_fraction": right_raised_fraction,
        "stability": stability,
        "upright_forearm_fraction": upright_fraction,
        "wrist_near_or_above_shoulder_fraction": near_shoulder_fraction,
    }
    return metrics, reasons


def select(selection):
    for length in (120, 100, 80, 60, 50, 40):
        for start in range(0, len(selection.motion) - length + 1, 4):
            stop = start + length
            if overlaps(start, stop, selection.occupied):
                continue
            _, reasons = check_clip(selection.positions[start:stop])
            if not reasons:
                selection.emit(start, stop)


def check(positions, policy, metadata):
    return check_clip(positions)
