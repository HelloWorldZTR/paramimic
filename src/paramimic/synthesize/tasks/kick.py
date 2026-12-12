"""Generated forward kicks with settled preparation and verified foot return."""

import numpy as np
import torch
from scipy.signal import find_peaks

from paramimic.geometry.skeleton import (
    HUMAN_FPS,
    LEFT_ANKLE,
    LEFT_FOOT,
    PELVIS,
    RIGHT_ANKLE,
    initial_root_coordinates,
)
from paramimic.synthesize.common.signals import (
    FOOT_INDICES,
    foot_xy_excursion,
    hip_axes,
    root_xy_excursion,
    runs,
)
from paramimic.tasks.definitions.kick import measure as measure_kick


def leg_coordinates(positions, ankle_index=RIGHT_ANKLE):
    lateral, forward, _ = hip_axes(positions)
    relative = positions[:, ankle_index, :2] - positions[:, PELVIS, :2]
    return (relative * forward).sum(axis=-1), (relative * lateral).sum(axis=-1)


def ground_signals(positions, settings):
    """Estimate bilateral foot clearance (m) and preceding frame speed (m/s)."""
    feet = positions[:, FOOT_INDICES]
    lower_heights = np.quantile(feet[:, :, 2], 0.05, axis=0)
    floor_heights = np.repeat([lower_heights[:2].min(), lower_heights[2:].min()], 2)
    clearance = feet[:, :, 2] - floor_heights
    # Backward finite difference preserves crop-final speed when slicing.
    transitions = np.linalg.norm(np.diff(feet, axis=0) * HUMAN_FPS, axis=-1)
    speed = np.concatenate([transitions[:1], transitions], axis=0)
    grounded = (clearance <= settings.maximum_ground_clearance_m).all(axis=1)
    grounded &= (speed <= settings.maximum_preparation_foot_speed_m_s).all(axis=1)
    return grounded, clearance, speed


def physical_check(positions, peak_frame, rules):
    """Validate forward right-leg kick geometry through peak +/- 3 frames."""
    right_forward, right_lateral = leg_coordinates(positions, RIGHT_ANKLE)
    left_forward, _ = leg_coordinates(positions, LEFT_ANKLE)
    ankle_height = positions[:, RIGHT_ANKLE, 2]
    _, _, heading = hip_axes(positions)
    heading_stop_frame = min(len(positions), peak_frame + 4)
    target_window = slice(max(0, peak_frame - 3), heading_stop_frame)
    preceding = slice(max(0, peak_frame - 18), peak_frame + 1)
    forward_excursion = float(
        right_forward[target_window].max() - right_forward[preceding].min()
    )
    left_peaks = find_peaks(left_forward, prominence=0.18, height=0.20, distance=10)[0]
    left_kicks = [
        int(frame)
        for frame in left_peaks
        if positions[frame, LEFT_ANKLE, 2] - positions[:, LEFT_ANKLE, 2].min() > 0.10
    ]
    command_forward = initial_root_coordinates(
        torch.as_tensor(positions)[None], RIGHT_ANKLE
    )[0, :, 0].numpy()
    metrics = {
        "forward_excursion_m": forward_excursion,
        "ankle_lift_m": float(ankle_height[target_window].max() - ankle_height.min()),
        "lateral_excursion_m": float(
            np.max(np.abs(right_lateral[target_window] - right_lateral[0]))
        ),
        "root_excursion_m": root_xy_excursion(positions),
        "support_foot_excursion_m": foot_xy_excursion(
            positions, (LEFT_ANKLE, LEFT_FOOT)
        ),
        "heading_change_rad": float(np.ptp(heading[:heading_stop_frame])),
        "whole_crop_heading_change_rad": float(np.ptp(heading)),
        "left_kick_frames": left_kicks,
        "command_forward_excursion_m": float(
            measure_kick(torch.as_tensor(positions)[None])[0]
        ),
        "source_metric_peak_frame": int(np.argmax(command_forward)),
    }
    failures = []
    if forward_excursion < rules.minimum_forward_excursion_m:
        failures.append("insufficient_forward_kick")
    if metrics["ankle_lift_m"] < rules.minimum_ankle_lift_m:
        failures.append("no_raised_kicking_ankle")
    if metrics["lateral_excursion_m"] > max(
        0.12, forward_excursion * rules.maximum_lateral_ratio
    ):
        failures.append("lateral_or_round_kick")
    for metric, maximum in (
        ("root_excursion_m", rules.maximum_root_excursion_m),
        ("support_foot_excursion_m", rules.maximum_support_foot_excursion_m),
        ("heading_change_rad", rules.maximum_heading_change_rad),
    ):
        if metrics[metric] > maximum:
            failures.append(metric + "_above_limit")
    if left_kicks:
        failures.append("left_kick_inside_crop")
    if abs(metrics["source_metric_peak_frame"] - peak_frame) > 5:
        failures.append("command_peak_not_selected_event")
    if (
        right_forward[0]
        > right_forward[target_window].max() - 0.7 * forward_excursion
    ):
        failures.append("crop_starts_mid_kick")
    return metrics, failures


def select(selection):
    """Start at the last settled support interval before a kick and end after landing."""
    rules = selection.policy.rules
    settings = selection.policy.generated
    minimum_frames, maximum_frames = settings.frame_bounds
    task_minimum, task_maximum = selection.task.frame_bounds
    if not task_minimum <= minimum_frames <= maximum_frames <= task_maximum:
        raise ValueError("Generated kick duration must fit the task motion bounds")
    right_forward, _ = leg_coordinates(selection.positions, RIGHT_ANKLE)
    peaks = find_peaks(
        right_forward,
        height=rules.minimum_peak_reach_m,
        prominence=rules.minimum_forward_excursion_m,
        distance=10,
    )[0]
    grounded, clearance, speed = ground_signals(selection.positions, settings)
    contact_intervals = runs(
        (clearance <= settings.maximum_ground_clearance_m).all(axis=1)
    )
    context = settings.preparation_frames
    prepared_starts = np.zeros(len(grounded), dtype=bool)
    for start in range(len(grounded) - context + 1):
        stop = start + context
        prepared_starts[start] = (
            clearance[start:stop] <= settings.maximum_ground_clearance_m
        ).all() and (
            speed[start + 1 : stop] <= settings.maximum_preparation_foot_speed_m_s
        ).all()
    support_intervals = [
        (start, stop + context - 1) for start, stop in runs(prepared_starts)
    ]
    for peak_index, peak_value in enumerate(peaks):
        peak = int(peak_value)
        previous_peak = int(peaks[peak_index - 1]) if peak_index else -1
        next_peak = (
            int(peaks[peak_index + 1]) if peak_index + 1 < len(peaks) else len(grounded)
        )
        preparations = [
            (start, stop)
            for start, stop in support_intervals
            if previous_peak < stop - context and stop <= peak
        ]
        if not preparations:
            continue
        preparation_start, preparation_stop = preparations[-1]
        recoveries = [
            (begin, min(end, next_peak))
            for begin, end in contact_intervals
            if peak < begin < next_peak
            and min(end, next_peak) - begin >= settings.recovery_contact_frames
        ]
        earliest_start = max(
            preparation_start, previous_peak + 1, peak - maximum_frames + 1
        )
        latest_start = preparation_stop - context
        windows = []
        for start in range(latest_start, earliest_start - 1, -1):
            for recovery_start, recovery_stop in recoveries:
                first_stop = max(
                    start + minimum_frames,
                    recovery_start + settings.recovery_contact_frames,
                )
                final_stop = min(recovery_stop, next_peak, start + maximum_frames)
                if first_stop > final_stop:
                    continue
                windows.extend(
                    (start, stop) for stop in range(first_stop, final_stop + 1)
                )
        for start, stop in sorted(windows, key=lambda window: (window[1], -window[0])):
            if selection.emit(start, stop, metadata={"local_peak_frame": peak - start}):
                break


def check(positions, policy, metadata):
    """Verify preparation, kick geometry, and foot retraction on the exact crop."""
    peak = int(metadata["local_peak_frame"])
    metrics, reasons = physical_check(positions, peak, policy.rules)
    settings = policy.generated
    grounded, clearance, speed = ground_signals(positions, settings)
    context = settings.preparation_frames
    contact_frames = settings.recovery_contact_frames
    if not grounded[:context].all():
        reasons.append("kick_start_not_grounded_preparation")
    if peak >= len(positions) - contact_frames:
        reasons.append("kick_contact_not_after_peak")
    if not (clearance[-contact_frames:] <= settings.maximum_ground_clearance_m).all():
        reasons.append("kick_end_without_sustained_ground_contact")
    right_forward, _ = leg_coordinates(positions, RIGHT_ANKLE)
    peak_forward = float(right_forward[max(0, peak - 3) : peak + 4].max())
    excursion = peak_forward - float(right_forward[0])
    returned_fraction = (peak_forward - right_forward[-contact_frames:]) / max(
        excursion, 1e-8
    )
    if float(returned_fraction.min()) < settings.minimum_return_fraction:
        reasons.append("kicking_foot_not_retracted_before_contact")
    metrics.update(
        initial_maximum_foot_clearance_m=float(clearance[:context].max()),
        initial_maximum_foot_speed_m_s=float(speed[:context].max()),
        final_maximum_foot_clearance_m=float(clearance[-contact_frames:].max()),
        final_maximum_foot_speed_m_s=float(speed[-contact_frames:].max()),
        final_minimum_return_fraction=float(returned_fraction.min()),
        final_stationary_contact=bool(grounded[-contact_frames:].all()),
    )
    return metrics, reasons
