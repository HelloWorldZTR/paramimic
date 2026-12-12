"""Shared walking, straight-path, and running/marching admission rules."""

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from paramimic.geometry.skeleton import (
    HUMAN_FPS,
    LEFT_ANKLE,
    LEFT_FOOT,
    PELVIS,
    RIGHT_ANKLE,
    RIGHT_FOOT,
)

from paramimic.synthesize.selection import recover_validated_window

from .signals import (
    foot_heights,
    hip_axes,
    overlaps,
    root_xy_excursion,
    runs,
    select_greedy_windows,
    torso_tilt,
)


def walking_signals(positions, smooth_frames, direction=1):
    """Return smoothed root velocity, travel heading, and signed forward speed (m/s)."""
    root_xy = positions[:, PELVIS, :2].astype(np.float64)
    velocity = np.gradient(root_xy, axis=0) * HUMAN_FPS
    velocity = uniform_filter1d(velocity, smooth_frames, axis=0, mode="nearest")
    _, _, heading = hip_axes(positions)
    if direction == -1:
        heading = heading + np.pi
    heading = uniform_filter1d(heading, smooth_frames, mode="nearest")
    forward = np.stack([np.cos(heading), np.sin(heading)], axis=-1)
    return {
        "root": root_xy,
        "velocity": velocity,
        "heading": heading,
        "forward_speed": (velocity * forward).sum(axis=-1),
    }


def check_walking_clip(positions, rules, direction=1):
    """Validate level-ground walking/back-walking gait and path geometry."""
    values = walking_signals(positions, rules.smooth_frames, direction)
    root = values["root"]
    displacement = root[-1] - root[0]
    distance = np.linalg.norm(displacement)
    travel_axis = displacement / max(distance, 1e-8)
    progress = (root - root[0]) @ travel_axis
    perpendicular = root - root[0] - progress[:, None] * travel_axis
    path = np.linalg.norm(np.diff(root, axis=0), axis=1).sum()
    speed = np.linalg.norm(values["velocity"], axis=1)
    travel_angles = np.unwrap(
        np.arctan2(values["velocity"][:, 1], values["velocity"][:, 0])
    )
    alignment = np.arctan2(
        np.sin(travel_angles - values["heading"]),
        np.cos(travel_angles - values["heading"]),
    )
    chunks = np.array(
        [speed[start : start + 10].mean() for start in range(0, len(speed), 10)]
    )
    feet = foot_heights(positions)
    ground = uniform_filter1d(feet.min(axis=1), 3, mode="nearest")
    ground_slope = np.polyfit(progress, ground, 1)[0] if distance > 0.01 else 100.0
    clearance = feet - np.quantile(feet, 0.05, axis=0)
    forward_axis = np.stack(
        [np.cos(values["heading"]), np.sin(values["heading"])], axis=-1
    )
    foot_relative = (
        (positions[:, [LEFT_ANKLE, RIGHT_ANKLE], :2] - root[:, None])
        * forward_axis[:, None]
    ).sum(axis=-1)
    foot_relative = uniform_filter1d(foot_relative, 3, axis=0, mode="nearest")
    peaks = [
        find_peaks(foot_relative[:, foot], prominence=0.10, distance=8)[0]
        for foot in range(2)
    ]
    events = sorted(
        (int(frame), foot) for foot, frames in enumerate(peaks) for frame in frames
    )
    alternation = (
        np.mean([first[1] != second[1] for first, second in zip(events, events[1:])])
        if len(events) > 1
        else 0.0
    )
    metrics = {
        "mean_path_speed_m_s": float(path / ((len(positions) - 1) / HUMAN_FPS)),
        "minimum_forward_speed_m_s": float(values["forward_speed"].min()),
        "net_to_path_ratio": float(distance / max(path, 1e-8)),
        "maximum_line_deviation_m": float(np.linalg.norm(perpendicular, axis=1).max()),
        "body_heading_span_deg": float(np.rad2deg(np.ptp(values["heading"]))),
        "body_heading_net_deg": float(
            np.rad2deg(abs(values["heading"][-1] - values["heading"][0]))
        ),
        "travel_direction_span_deg": float(np.rad2deg(np.ptp(travel_angles))),
        "maximum_forward_direction_error_deg": float(
            np.rad2deg(np.abs(alignment).max())
        ),
        "speed_profile_cv": float(chunks.std() / max(chunks.mean(), 1e-8)),
        "minimum_relative_speed": float(speed.min() / max(speed.mean(), 1e-8)),
        "ground_height_range_m": float(
            np.quantile(ground, 0.95) - np.quantile(ground, 0.05)
        ),
        "ground_height_drift_m": float(abs(ground[-5:].mean() - ground[:5].mean())),
        "ground_slope": float(abs(ground_slope)),
        "maximum_torso_tilt_deg": float(np.rad2deg(torso_tilt(positions)).max()),
        "flight_fraction": float((clearance > 0.04).all(axis=1).mean()),
        "foot_swing_ranges_m": np.ptp(foot_relative, axis=0).tolist(),
        "foot_peak_counts": [len(frames) for frames in peaks],
        "alternation_fraction": float(alternation),
        "maximum_step_gap_s": (
            float(max(np.diff([frame for frame, _ in events]) / HUMAN_FPS))
            if len(events) > 1
            else 100.0
        ),
    }
    lower_limits = {
        "mean_path_speed_m_s": rules.minimum_mean_speed_m_s,
        "minimum_forward_speed_m_s": rules.minimum_forward_speed_m_s,
        "net_to_path_ratio": rules.minimum_net_to_path_ratio,
        "minimum_relative_speed": rules.minimum_relative_speed,
    }
    upper_limits = {
        "maximum_line_deviation_m": rules.maximum_line_deviation_m,
        "maximum_forward_direction_error_deg": rules.maximum_forward_direction_error_deg,
        "maximum_torso_tilt_deg": rules.maximum_torso_tilt_deg,
        "maximum_step_gap_s": rules.maximum_step_gap_s,
        "body_heading_span_deg": rules.maximum_body_heading_span_deg,
        "body_heading_net_deg": rules.maximum_body_heading_net_deg,
        "travel_direction_span_deg": rules.maximum_travel_direction_span_deg,
        "speed_profile_cv": rules.maximum_speed_profile_cv,
        "ground_height_range_m": rules.maximum_ground_height_range_m,
        "ground_height_drift_m": rules.maximum_ground_height_drift_m,
        "ground_slope": rules.maximum_ground_slope,
        "flight_fraction": rules.maximum_flight_fraction,
    }
    failures = [
        name for name, limit in lower_limits.items() if metrics[name] < limit
    ] + [name for name, limit in upper_limits.items() if metrics[name] > limit]
    if (
        min(metrics["foot_swing_ranges_m"]) < rules.minimum_foot_swing_range_m
        or min(metrics["foot_peak_counts"]) < 1
        or alternation < 0.8
    ):
        failures.append("missing_alternating_walking_steps")
    return metrics, failures


def select_walking_windows(positions, rules, direction=1):
    """Select longest nonoverlapping straight walking windows."""
    active = (
        walking_signals(positions, rules.smooth_frames, direction)["forward_speed"]
        >= rules.minimum_forward_speed_m_s
    )
    return select_greedy_windows(
        positions,
        active,
        rules.minimum_frames,
        rules.maximum_frames,
        rules.search_stride,
        lambda crop: check_walking_clip(crop, rules, direction),
    )


def straight_metrics(positions, rules):
    """Measure straight-line path consistency for running clips."""
    root = positions[:, PELVIS, :2].astype(np.float64)
    displacement = root[-1] - root[0]
    distance = np.linalg.norm(displacement)
    travel_axis = displacement / max(distance, 1e-8)
    offset = root - root[0]
    progress = offset @ travel_axis
    perpendicular = offset - progress[:, None] * travel_axis
    path = np.linalg.norm(np.diff(root, axis=0), axis=1).sum()
    _, _, heading = hip_axes(positions)
    heading = uniform_filter1d(heading, rules.smooth_frames, mode="nearest")
    velocity = uniform_filter1d(
        np.gradient(root, axis=0), rules.smooth_frames, axis=0, mode="nearest"
    )
    direction_angles = np.unwrap(np.arctan2(velocity[:, 1], velocity[:, 0]))
    metrics = {
        "net_to_path_ratio": float(distance / max(path, 1e-8)),
        "maximum_line_deviation_m": float(np.linalg.norm(perpendicular, axis=1).max()),
        "body_heading_span_deg": float(np.rad2deg(np.ptp(heading))),
        "body_heading_net_deg": float(np.rad2deg(abs(heading[-1] - heading[0]))),
        "travel_direction_span_deg": float(np.rad2deg(np.ptp(direction_angles))),
    }
    failures = []
    if metrics["net_to_path_ratio"] < rules.minimum_net_to_path_ratio:
        failures.append("curved_or_backtracking_path")
    if metrics["maximum_line_deviation_m"] > rules.maximum_line_deviation_m:
        failures.append("deviates_from_start_end_line")
    if metrics["body_heading_span_deg"] > rules.maximum_body_heading_span_deg:
        failures.append("body_heading_turn_inside_clip")
    if metrics["body_heading_net_deg"] > rules.maximum_body_heading_net_deg:
        failures.append("body_heading_changed_at_end")
    if metrics["travel_direction_span_deg"] > rules.maximum_travel_direction_span_deg:
        failures.append("travel_direction_turn_inside_clip")
    return metrics, failures


def running_movement_signals(positions, smooth_frames):
    """Return smoothed speed, forward speed, and lateral speed (m/s)."""
    lateral, forward, _ = hip_axes(positions)
    velocity = np.gradient(positions[:, PELVIS, :2], axis=0) * HUMAN_FPS
    return {
        "speed": uniform_filter1d(
            np.linalg.norm(velocity, axis=1), smooth_frames, mode="nearest"
        ),
        "forward": uniform_filter1d(
            (velocity * forward).sum(axis=1), smooth_frames, mode="nearest"
        ),
        "lateral": uniform_filter1d(
            (velocity * lateral).sum(axis=1), smooth_frames, mode="nearest"
        ),
    }


def propose_running_windows(positions, rules):
    """Propose candidate jog and march spans across the full sequence."""
    signals = running_movement_signals(positions, rules.smooth_frames)
    output = []
    for task_name, condition in (
        ("jog", (signals["speed"] >= 0.60) & (signals["forward"] >= 0.50)),
        ("march", signals["speed"] <= 0.35),
    ):
        for begin, end in runs(condition):
            if end - begin < rules.minimum_frames:
                continue
            pieces = int(np.ceil((end - begin) / rules.maximum_frames))
            boundaries = np.linspace(begin, end, pieces + 1, dtype=int)
            output.extend(
                (task_name, int(lower), int(upper))
                for lower, upper in zip(boundaries[:-1], boundaries[1:])
                if upper - lower >= rules.minimum_frames
            )
    return output


def classify_running_clip(positions, rules):
    """Return ('jog'|'march'|None, metrics, failures) for shared running gait gates."""
    root = positions[:, PELVIS]
    velocities = np.diff(root[:, :2], axis=0) * HUMAN_FPS
    speed = np.linalg.norm(velocities, axis=1)
    signals = running_movement_signals(positions, rules.smooth_frames)
    mean_speed = float(speed.mean())
    feet = foot_heights(positions)
    floor = np.quantile(feet, 0.05, axis=0)
    clearance = feet - floor
    smooth_clearance = uniform_filter1d(clearance, 3, axis=0, mode="nearest")
    peaks = [
        find_peaks(
            smooth_clearance[:, foot],
            height=rules.peak_height_m,
            prominence=rules.peak_prominence_m,
            distance=4,
        )[0]
        for foot in range(2)
    ]
    events = sorted(
        (int(frame), foot)
        for foot, foot_peaks in enumerate(peaks)
        for frame in foot_peaks
    )
    alternation = (
        np.mean(
            [first[1] != second[1] for first, second in zip(events[:-1], events[1:])]
        )
        if len(events) > 1
        else 0.0
    )
    simultaneous = sum(
        any(abs(int(frame) - int(other)) <= 2 for other in peaks[1 - foot])
        for foot in range(2)
        for frame in peaks[foot]
    ) / max(len(events), 1)
    intervals = np.concatenate(
        [np.diff(foot_peaks) / HUMAN_FPS for foot_peaks in peaks]
    )
    step_intervals = np.diff([frame for frame, _ in events]) / HUMAN_FPS
    interval_cv = (
        float(intervals.std() / max(intervals.mean(), 1e-8)) if len(intervals) else 1.0
    )
    flight = (clearance > rules.flight_clearance_m).all(axis=1)
    ground_speed = np.minimum(
        np.linalg.norm(
            np.gradient(positions[:, [LEFT_ANKLE, RIGHT_ANKLE], :2], axis=0)
            * HUMAN_FPS,
            axis=-1,
        ),
        np.linalg.norm(
            np.gradient(positions[:, [LEFT_FOOT, RIGHT_FOOT], :2], axis=0) * HUMAN_FPS,
            axis=-1,
        ),
    )
    support = (clearance < rules.support_clearance_m) & (
        np.abs(np.gradient(feet, axis=0) * HUMAN_FPS)
        < rules.maximum_support_vertical_speed_m_s
    )
    support_values = ground_speed[support]
    metrics = {
        "mean_path_speed_m_s": mean_speed,
        "forward_path_fraction": float(
            np.maximum(signals["forward"], 0).sum() / max(signals["speed"].sum(), 1e-8)
        ),
        "lateral_path_fraction": float(
            np.abs(signals["lateral"]).sum() / max(signals["speed"].sum(), 1e-8)
        ),
        "backward_fraction": float((signals["forward"] < -0.2).mean()),
        "pause_fraction": float((signals["speed"] < 0.5).mean()),
        "root_excursion_m": root_xy_excursion(positions),
        "root_net_displacement_m": float(np.linalg.norm(root[-1, :2] - root[0, :2])),
        "peak_counts": [len(foot_peaks) for foot_peaks in peaks],
        "alternation_fraction": float(alternation),
        "simultaneous_peak_fraction": float(simultaneous),
        "step_rate_hz": (
            float(1.0 / np.median(step_intervals))
            if len(step_intervals) and np.median(step_intervals) > 0
            else 0.0
        ),
        "maximum_step_gap_s": (
            float(step_intervals.max()) if len(step_intervals) else 100.0
        ),
        "maximum_double_support_frames": max(
            [
                stop - start
                for start, stop in runs(
                    (clearance < rules.flight_clearance_m).all(axis=1)
                )
            ]
            or [0]
        ),
        "stride_interval_cv": interval_cv,
        "flight_fraction": float(flight.mean()),
        "flight_runs": len(runs(flight)),
        "support_frames_by_foot": support.sum(axis=0).tolist(),
        "median_support_speed_m_s": (
            float(np.median(support_values)) if len(support_values) else 100.0
        ),
        "maximum_torso_tilt_rad": float(torso_tilt(positions).max()),
    }
    failures = []
    if min(metrics["peak_counts"]) < rules.minimum_peaks_per_foot:
        failures.append("insufficient_bilateral_stride_cycles")
    if alternation < rules.minimum_alternation_fraction:
        failures.append("nonalternating_leg_cycles")
    if simultaneous > rules.maximum_simultaneous_peak_fraction:
        failures.append("synchronous_hopping_instead_of_running")
    if (
        not rules.minimum_step_rate_hz
        <= metrics["step_rate_hz"]
        <= rules.maximum_step_rate_hz
    ):
        failures.append("step_cadence_outside_running_gate")
    if interval_cv > rules.maximum_stride_interval_cv:
        failures.append("irregular_stride_cycles")
    if metrics["maximum_step_gap_s"] > rules.maximum_step_gap_s:
        failures.append("long_pause_between_steps")
    if metrics["maximum_double_support_frames"] > rules.maximum_double_support_frames:
        failures.append("standing_or_walk_pause_inside_running_crop")
    if (
        metrics["flight_fraction"] < rules.minimum_flight_fraction
        or metrics["flight_runs"] < rules.minimum_flight_runs
    ):
        failures.append("no_repeated_running_flight_evidence")
    if min(metrics["support_frames_by_foot"]) < 3:
        failures.append("insufficient_alternating_support_evidence")
    if metrics["median_support_speed_m_s"] > rules.maximum_median_support_speed_m_s:
        failures.append("support_foot_sliding_or_treadmill_motion")
    if metrics["maximum_torso_tilt_rad"] > rules.maximum_torso_tilt_rad:
        failures.append("bent_or_mixed_upper_body_motion")
    task_name = None
    if mean_speed >= rules.jog_minimum_mean_speed_m_s:
        if (
            metrics["forward_path_fraction"] < rules.jog_minimum_forward_fraction
            or metrics["lateral_path_fraction"] > rules.jog_maximum_lateral_fraction
            or metrics["backward_fraction"] > rules.maximum_backward_fraction
            or metrics["pause_fraction"] > rules.jog_maximum_pause_fraction
        ):
            failures.append("not_continuous_forward_running")
        else:
            task_name = "jog"
    elif (
        mean_speed <= rules.march_maximum_mean_speed_m_s
        and metrics["root_excursion_m"] <= rules.march_maximum_excursion_m
        and metrics["root_net_displacement_m"] <= rules.march_maximum_net_displacement_m
    ):
        task_name = "march"
    else:
        failures.append("ambiguous_travel_or_stationarity")
    return (None if failures else task_name), metrics, failures


def trim_to_running_cycles(positions, rules):
    """Discard stationary prefix/suffix instead of relabelling the whole sequence."""
    feet = foot_heights(positions)
    raw_clearance = feet - np.quantile(feet, 0.05, axis=0)
    clearance = uniform_filter1d(raw_clearance, 3, axis=0, mode="nearest")
    peaks = sorted(
        int(frame)
        for foot in range(2)
        for frame in find_peaks(
            clearance[:, foot],
            height=rules.peak_height_m,
            prominence=rules.peak_prominence_m,
            distance=4,
        )[0]
    )
    if len(peaks) < 4:
        return None
    active = np.flatnonzero((raw_clearance > rules.activity_clearance_m).any(axis=1))
    if not len(active):
        return None
    begin = max(0, int(active[0]) - 1)
    end = min(len(positions), int(active[-1]) + 2)
    return (begin, end) if end - begin >= rules.minimum_frames else None


def select_straight_running_windows(positions, gait_rules, path_rules):
    """Longest valid straight jog windows first, then remaining nonoverlapping spans."""
    selected = []
    for length in range(len(positions), gait_rules.minimum_frames - 1, -1):
        for begin in range(len(positions) - length + 1):
            end = begin + length
            if overlaps(begin, end, selected):
                continue
            clip = positions[begin:end]
            _, path_failures = straight_metrics(clip, path_rules)
            if path_failures:
                continue
            task_name, _, gait_failures = classify_running_clip(clip, gait_rules)
            if task_name != "jog" or gait_failures:
                continue
            selected.append((begin, end))
    return sorted(selected)


def select_running_task(selection):
    """Use the shared running detector and emit only clips matching the requested task."""
    rules = selection.policy.rules
    occupied = []
    for proposed_task, begin, end in propose_running_windows(
        selection.positions, rules
    ):
        trimmed = trim_to_running_cycles(selection.positions[begin:end], rules)
        if trimmed is None:
            continue
        begin, end = begin + trimmed[0], begin + trimmed[1]
        if overlaps(begin, end, occupied):
            continue
        positions = selection.forward_kinematics(selection.motion[begin:end])
        task_name, _, reasons = classify_running_clip(positions, rules)
        if reasons or task_name != proposed_task:
            continue
        occupied.append((begin, end))
        if task_name != selection.task_name:
            continue
        if task_name == "march":
            selection.emit(begin, end, positions=positions, checked=True)
        else:
            for local_start, local_stop in select_straight_running_windows(
                positions, rules, selection.policy.straight
            ):
                selection.emit(begin + local_start, begin + local_stop)

    recover_validated_window(selection)
