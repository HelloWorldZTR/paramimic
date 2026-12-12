"""Continuous circular walking parent arcs and validated child subarcs."""

import numpy as np
import torch
from scipy.signal import savgol_filter

from paramimic.geometry.skeleton import (
    HUMAN_FPS,
    LEFT_WRIST,
    PELVIS,
    RIGHT_WRIST,
    fit_circle,
)
from paramimic.synthesize.common.locomotion import check_walking_clip
from paramimic.synthesize.common.signals import select_greedy_windows
from paramimic.tasks import get_task
from paramimic.tasks.definitions.turn import heading_change

# Retain ordinary gait checks but omit geometry that only applies to straight walks.
STRAIGHT_ONLY_FAILURES = {
    "net_to_path_ratio",
    "maximum_line_deviation_m",
    "body_heading_span_deg",
    "body_heading_net_deg",
    "travel_direction_span_deg",
    "ground_slope",
}


def arc_metrics(positions, rules):
    """Fit a circle to root XY positions and measure steady turning kinematics."""
    root_xy = np.asarray(positions[:, PELVIS, :2], dtype=np.float64)
    elapsed = np.arange(len(root_xy), dtype=np.float64) / HUMAN_FPS
    centered = root_xy - root_xy.mean(axis=0)
    if np.linalg.matrix_rank(centered) < 2:
        return {"valid_circle": False}
    centers, radii = fit_circle(torch.as_tensor(root_xy)[None])
    center = centers[0].numpy()
    radius = float(radii[0])
    radial_vectors = root_xy - center
    radial_errors = np.linalg.norm(radial_vectors, axis=1) - radius
    phase = np.unwrap(np.arctan2(radial_vectors[:, 1], radial_vectors[:, 0]))
    phase_delta = float(phase[-1] - phase[0])
    if abs(phase_delta) < 1e-6:
        return {"valid_circle": False}

    step_dt = 1.0 / HUMAN_FPS
    velocity = savgol_filter(
        root_xy, rules.arc_smooth_frames, 3, deriv=1, delta=step_dt, axis=0
    )
    path_heading = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    path_turn = float(path_heading[-1] - path_heading[0])
    turn_direction = float(np.sign(phase_delta))
    path_rate = savgol_filter(
        path_heading, rules.arc_smooth_frames, 3, deriv=1, delta=step_dt
    )
    mean_turn_rate = abs(phase_delta) / elapsed[-1]
    block_times = np.linspace(0, elapsed[-1], rules.arc_blocks + 1)
    block_turns = np.diff(np.interp(block_times, elapsed, path_heading))
    block_fractions = block_turns * turn_direction / abs(phase_delta)
    reference_phase = phase[0] + phase_delta * elapsed / elapsed[-1]
    tangent = phase + turn_direction * np.pi / 2
    tangent_error = np.arctan2(
        np.sin(path_heading - tangent), np.cos(path_heading - tangent)
    )
    body_turn = float(heading_change(torch.as_tensor(positions)[None])[0])
    path_length = float(np.linalg.norm(np.diff(root_xy, axis=0), axis=1).sum())
    radial_rmse = float(np.sqrt(np.mean(np.square(radial_errors))))
    return {
        "valid_circle": True,
        "body_turn_rad": body_turn,
        "path_turn_rad": -path_turn,
        "circle_turn_rad": -phase_delta,
        "radius_m": radius,
        "circle_center_xy_m": center.tolist(),
        "path_m": path_length,
        "radial_rmse_m": radial_rmse,
        "relative_radial_rmse": radial_rmse / radius,
        "maximum_radial_error_m": float(np.abs(radial_errors).max()),
        "phase_linearity_error_fraction": float(
            np.abs(phase - reference_phase).max() / abs(phase_delta)
        ),
        "block_turn_fractions": block_fractions.tolist(),
        "minimum_block_turn_fraction": float(block_fractions.min()),
        "maximum_block_turn_fraction": float(block_fractions.max()),
        "continuous_turning_fraction": float(
            (
                path_rate * turn_direction
                >= rules.minimum_relative_turn_rate * mean_turn_rate
            ).mean()
        ),
        "turn_direction_consistency": float(
            abs(path_turn) / max(np.abs(np.diff(path_heading)).sum(), 1e-8)
        ),
        "maximum_tangent_error_rad": float(np.abs(tangent_error).max()),
        "body_circle_angle_difference_rad": abs(body_turn + phase_delta),
        "path_circle_angle_difference_rad": abs(path_turn - phase_delta),
    }


def check_clip(positions, rules, *, minimum_frames=None, maximum_frames=None):
    """Require the full crop to be a steady circular arc with ordinary walking gait."""
    min_len = rules.minimum_frames if minimum_frames is None else minimum_frames
    max_len = rules.maximum_frames if maximum_frames is None else maximum_frames
    if not min_len <= len(positions) <= max_len:
        return {}, ["outside_continuous_arc_duration"]
    metrics = arc_metrics(positions, rules)
    if not metrics["valid_circle"]:
        return metrics, ["degenerate_circle_fit"]
    task = get_task("turn")
    failures = []
    if not task.accepts(
        [metrics["body_turn_rad"], metrics["radius_m"]], len(positions)
    ):
        failures.append("outside_turn_command_bounds")
    if metrics["body_turn_rad"] * metrics["circle_turn_rad"] <= 0:
        failures.append("body_path_direction_disagreement")
    upper_limits = {
        "radial_rmse_m": rules.maximum_radial_rmse_m,
        "relative_radial_rmse": rules.maximum_relative_radial_rmse,
        "maximum_radial_error_m": rules.maximum_radial_error_m,
        "phase_linearity_error_fraction": rules.maximum_phase_linearity_error_fraction,
        "maximum_block_turn_fraction": rules.maximum_block_turn_fraction,
        "maximum_tangent_error_rad": rules.maximum_tangent_error_rad,
        "body_circle_angle_difference_rad": rules.maximum_body_circle_angle_difference_rad,
        "path_circle_angle_difference_rad": rules.maximum_path_circle_angle_difference_rad,
    }
    lower_limits = {
        "minimum_block_turn_fraction": rules.minimum_block_turn_fraction,
        "continuous_turning_fraction": rules.minimum_continuous_turning_fraction,
        "turn_direction_consistency": rules.minimum_turn_direction_consistency,
    }
    failures.extend(
        name for name, limit in upper_limits.items() if metrics[name] > limit
    )
    failures.extend(
        name for name, limit in lower_limits.items() if metrics[name] < limit
    )
    if failures:
        return metrics, failures

    gait, gait_failures = check_walking_clip(positions, rules)
    failures.extend(
        reason for reason in gait_failures if reason not in STRAIGHT_ONLY_FAILURES
    )
    metrics["gait"] = gait
    if gait["mean_path_speed_m_s"] > rules.maximum_mean_speed_m_s:
        failures.append("above_ordinary_walking_speed")
    wrists_above_pelvis = (
        positions[:, [LEFT_WRIST, RIGHT_WRIST], 2] - positions[:, :1, 2]
    )
    raised_fraction = (wrists_above_pelvis > rules.raised_wrist_height_m).mean(axis=0)
    metrics["raised_wrist_fractions"] = raised_fraction.tolist()
    if float(raised_fraction.max()) > rules.maximum_raised_wrist_fraction:
        failures.append("nonordinary_raised_arm_posture")
    return metrics, failures


def subarcs(positions, parent_metrics, rules, crop_policy):
    """Choose at most one validated child crop per target angle within a parent arc."""
    minimum = crop_policy.minimum_frames
    if not 3 <= minimum <= len(positions):
        return []
    candidates = []
    tensor = torch.as_tensor(positions)
    for start in range(
        0, len(positions) - minimum + 1, crop_policy.search_stride_frames
    ):
        maximum_stop = min(start + crop_policy.maximum_frames, len(positions))
        for stop in range(start + minimum, maximum_stop + 1):
            if start == 0 and stop == len(positions):
                continue
            angle = abs(float(np.rad2deg(heading_change(tensor[None, start:stop])[0])))
            candidates.append((angle, start, stop))
    selected = []
    seen = set()
    cached_checks = {}
    parent_angle = abs(float(np.rad2deg(parent_metrics["body_turn_rad"])))
    for target in crop_policy.target_angles_deg:
        if abs(parent_angle - target) <= crop_policy.angle_tolerance_deg:
            continue
        matches = sorted(
            (
                candidate
                for candidate in candidates
                if abs(candidate[0] - target) <= crop_policy.angle_tolerance_deg
            ),
            key=lambda candidate: (
                abs(candidate[0] - target),
                -(candidate[2] - candidate[1]),
                candidate[1],
            ),
        )
        for _, start, stop in matches:
            if (start, stop) in seen:
                continue
            if (start, stop) not in cached_checks:
                metrics, reasons = check_clip(
                    positions[start:stop],
                    rules,
                    minimum_frames=crop_policy.minimum_frames,
                    maximum_frames=crop_policy.maximum_frames,
                )
                if (
                    not reasons
                    and abs(metrics["radius_m"] / parent_metrics["radius_m"] - 1.0)
                    > crop_policy.maximum_parent_radius_error_fraction
                ):
                    reasons.append("parent_child_radius_disagreement")
                cached_checks[start, stop] = reasons
            if cached_checks[start, stop]:
                continue
            selected.append((start, stop))
            seen.add((start, stop))
            break
    return selected


def select(selection):
    """Admit long parent arcs first, then emit independently rechecked child arcs."""
    policy = selection.policy
    rules = policy.rules
    parents = select_greedy_windows(
        selection.positions,
        np.ones(len(selection.motion), dtype=bool),
        rules.minimum_frames,
        rules.maximum_frames,
        rules.search_stride,
        lambda crop: check_clip(crop, rules),
    )
    for start, stop, _ in parents:
        positions = selection.forward_kinematics(selection.motion[start:stop])
        metrics, reasons = check_clip(positions, rules)
        if reasons or not selection.emit(
            start, stop, positions=positions, checked=True
        ):
            continue
        if not policy.augmentation.enabled:
            continue
        crop_policies = [policy.augmentation]
        if policy.augmentation.short_subarcs.enabled:
            crop_policies.append(policy.augmentation.short_subarcs)
        seen = set()
        for crop_policy in crop_policies:
            for begin, end in subarcs(positions, metrics, rules, crop_policy):
                if (begin, end) in seen:
                    continue
                seen.add((begin, end))
                selection.emit(
                    start + begin,
                    start + end,
                    duplicate_fraction=1.01,
                    metadata={
                        "parent_radius_m": metrics["radius_m"],
                        "minimum_frames": crop_policy.minimum_frames,
                        "maximum_frames": crop_policy.maximum_frames,
                        "maximum_parent_radius_error_fraction": crop_policy.maximum_parent_radius_error_fraction,
                    },
                )


def check(positions, policy, metadata):
    """Validate parent arc or child subarc with parent-radius agreement."""
    metrics, reasons = check_clip(
        positions,
        policy.rules,
        minimum_frames=metadata.get("minimum_frames"),
        maximum_frames=metadata.get("maximum_frames"),
    )
    if not reasons and "parent_radius_m" in metadata:
        radius_error = abs(metrics["radius_m"] / metadata["parent_radius_m"] - 1.0)
        if radius_error > metadata["maximum_parent_radius_error_fraction"]:
            reasons.append("parent_child_radius_disagreement")
    return metrics, reasons
