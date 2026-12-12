"""Generated right-hand reach approach and stable target hold selection."""

import numpy as np

from paramimic.geometry.skeleton import (
    HUMAN_FPS,
    LEFT_ANKLE,
    LEFT_FOOT,
    LEFT_WRIST,
    PELVIS,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_SHOULDER,
    RIGHT_FOOT,
    RIGHT_WRIST,
)
from paramimic.synthesize.common.signals import (
    hip_axes,
    joint_angle_deg,
    root_xy_excursion,
    torso_tilt,
)


def hold_stability(wrist, hold_frames):
    """Return (target_xyz, hold_span_m, hold_speed_m_s) over the trailing hold."""
    hold = wrist[-hold_frames:]
    target = hold.mean(axis=0)
    span = float(np.linalg.norm(hold - target, axis=-1).max())
    speed = float(np.linalg.norm(np.diff(hold, axis=0), axis=-1).mean() * HUMAN_FPS)
    return target, span, speed


def crop_metrics(positions, rules):
    """Measure stationary single-arm reach quality on a candidate crop."""
    right = positions[:, RIGHT_WRIST]
    left = positions[:, LEFT_WRIST]
    root = positions[:, PELVIS]
    target, hold_span, hold_speed = hold_stability(right, rules.hold_frames)
    right_displacement = float(np.linalg.norm(target - right[0]))
    left_displacement = float(np.linalg.norm(left - left[0], axis=1).max())
    elbow = float(
        joint_angle_deg(
            positions[-rules.hold_frames :], RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST
        ).mean()
    )
    _, _, heading = hip_axes(positions)
    metrics = {
        "hold_span_m": hold_span,
        "hold_speed_m_s": hold_speed,
        "right_wrist_displacement_m": right_displacement,
        "left_wrist_displacement_m": left_displacement,
        "arm_extension_m": float(
            np.linalg.norm(
                (
                    positions[-rules.hold_frames :, RIGHT_WRIST]
                    - positions[-rules.hold_frames :, RIGHT_SHOULDER]
                ).mean(axis=0)
            )
        ),
        "elbow_angle_deg": elbow,
        "root_excursion_m": root_xy_excursion(positions),
        "foot_excursion_m": float(
            np.linalg.norm(
                positions[:, [LEFT_ANKLE, RIGHT_ANKLE], :]
                - positions[:1, [LEFT_ANKLE, RIGHT_ANKLE], :],
                axis=-1,
            ).max()
        ),
        # Toe heights before any crop-specific grounding: at least one toe near Z=0.
        "maximum_both_feet_height_m": float(
            positions[:, [LEFT_FOOT, RIGHT_FOOT], 2].min(axis=1).max()
        ),
        "torso_tilt_rad": float(torso_tilt(positions).max()),
        "heading_span_deg": float(np.rad2deg(np.ptp(heading))),
        "maximum_left_wrist_above_root_m": float((left[:, 2] - root[:, 2]).max()),
    }
    checks = {
        "raised_noncontrolled_arm": metrics["maximum_left_wrist_above_root_m"]
        > rules.maximum_left_wrist_above_root_m,
        "unstable_target": hold_span > rules.maximum_hold_span_m
        or hold_speed > rules.maximum_hold_speed_m_s,
        "insufficient_approach": right_displacement
        < rules.minimum_wrist_displacement_m,
        "body_translation": metrics["root_excursion_m"] > rules.maximum_root_excursion_m,
        "foot_motion": metrics["foot_excursion_m"] > rules.maximum_foot_excursion_m,
        "both_feet_airborne": metrics["maximum_both_feet_height_m"]
        > rules.maximum_both_feet_height_m,
        "torso_bending": metrics["torso_tilt_rad"] > rules.maximum_torso_tilt_rad,
        "bilateral_or_left_action": left_displacement
        > rules.maximum_left_wrist_displacement_m,
        "body_turn": metrics["heading_span_deg"] > rules.maximum_heading_span_deg,
    }
    return metrics, [name for name, failed in checks.items() if failed]


def outbound_metrics(positions, settings):
    """Separate an outbound approach from withdrawal without restricting target Z."""
    preparation_frames = settings.preparation_frames
    hold_frames = settings.hold_frames
    if len(positions) < preparation_frames + hold_frames + 2:
        return {}, ["reach_event_too_short"]
    wrist = positions[:, RIGHT_WRIST]
    shoulder = positions[:, RIGHT_SHOULDER]
    elbow = positions[:, RIGHT_ELBOW]
    arm_length = np.linalg.norm(shoulder - elbow, axis=-1) + np.linalg.norm(
        elbow - wrist, axis=-1
    )
    from_hanging = (wrist - shoulder).copy()
    from_hanging[:, 2] += arm_length
    departure = np.linalg.norm(from_hanging, axis=-1)
    target, hold_span, hold_speed = hold_stability(wrist, hold_frames)
    distances = np.linalg.norm(wrist - target, axis=-1)
    approach = wrist[: -hold_frames + 1]
    increments = np.diff(distances[: len(approach)])
    path = float(np.linalg.norm(np.diff(approach, axis=0), axis=-1).sum())
    displacement = float(np.linalg.norm(target - wrist[0]))
    initial_departure = float(departure[:preparation_frames].mean())
    target_departure = float(departure[-hold_frames:].mean())
    metrics = {
        "generated_hold_span_m": hold_span,
        "generated_hold_speed_m_s": hold_speed,
        "preparation_wrist_speed_m_s": float(
            np.linalg.norm(np.diff(wrist[:preparation_frames], axis=0), axis=-1).max()
            * HUMAN_FPS
        ),
        "initial_departure_from_hanging_m": initial_departure,
        "target_departure_from_hanging_m": target_departure,
        "outward_departure_gain_m": target_departure - initial_departure,
        "prehold_departure_overshoot_m": float(
            departure[:-hold_frames].max() - target_departure
        ),
        "outbound_progress_fraction": float(
            np.maximum(-increments, 0).sum() / max(np.abs(increments).sum(), 1e-8)
        ),
        "outbound_path_efficiency": displacement / max(path, displacement, 1e-8),
    }
    checks = {
        "reach_hold_not_stable_long_enough": hold_span > settings.maximum_hold_span_m
        or hold_speed > settings.maximum_hold_speed_m_s,
        "reach_starts_during_motion": metrics["preparation_wrist_speed_m_s"]
        > settings.maximum_preparation_speed_m_s,
        "reach_target_is_relaxed_arm": target_departure
        < settings.minimum_target_departure_m,
        "reach_is_withdrawal_not_outbound": metrics["outward_departure_gain_m"]
        < settings.minimum_departure_gain_m,
        "reach_returns_from_earlier_extension": metrics["prehold_departure_overshoot_m"]
        > settings.maximum_departure_overshoot_m,
        "reach_approach_reverses_or_loops": metrics["outbound_progress_fraction"]
        < settings.minimum_progress_fraction
        or metrics["outbound_path_efficiency"] < settings.minimum_path_efficiency,
    }
    return metrics, [name for name, failed in checks.items() if failed]


def select(selection):
    """Select the first chronologically valid outbound reach and hold."""
    rules = selection.policy.rules
    generated = selection.policy.generated
    wrist = selection.positions[:, RIGHT_WRIST]
    for end in range(rules.minimum_frames, len(selection.positions) + 1):
        _, span, speed = hold_stability(wrist[:end], rules.hold_frames)
        if span > rules.maximum_hold_span_m or speed > rules.maximum_hold_speed_m_s:
            continue
        starts = range(
            max(0, end - rules.maximum_frames), end - rules.minimum_frames + 1, 2
        )
        # Prefer the latest valid preparation before the first stable hold.
        for begin in reversed(starts):
            crop = selection.positions[begin:end]
            _, event_failures = outbound_metrics(crop, generated)
            if event_failures:
                continue
            _, crop_failures = crop_metrics(crop, rules)
            if not crop_failures:
                selection.emit(begin, end)
                return


def check(positions, policy, metadata):
    metrics, failures = crop_metrics(positions, policy.rules)
    event_metrics, event_failures = outbound_metrics(positions, policy.generated)
    metrics.update(event_metrics)
    return metrics, failures + event_failures
