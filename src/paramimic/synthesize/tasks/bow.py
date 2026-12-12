"""Discover and validate stationary standing bow cycles in generated motion."""

import numpy as np
import torch
from scipy.signal import find_peaks

from paramimic.geometry.skeleton import HEAD, HUMAN_FPS, PELVIS
from paramimic.synthesize.common.signals import foot_xy_excursion, root_xy_excursion
from paramimic.tasks.definitions.bow import pitch as measure_pitch


def bow_pitch(positions):
    return measure_pitch(torch.as_tensor(positions)[None])[0].numpy()


def check_clip(positions, peak_frame, rules):
    """Check stationary bow geometry and measure the complete standing cycle."""
    pitch_values = bow_pitch(positions)
    upright_threshold = min(
        rules.upright_angle_rad, float(pitch_values[peak_frame]) * 0.35
    )
    root = positions[:, PELVIS]
    excursion = root_xy_excursion(positions)
    foot_excursion = foot_xy_excursion(positions)
    root_drop = float(root[0, 2] - root[:, 2].min())
    angle = float(pitch_values.max())
    reasons = []
    if not (
        np.all(np.abs(pitch_values[:4]) < upright_threshold)
        and np.all(np.abs(pitch_values[-4:]) < upright_threshold)
        and 4 <= peak_frame < len(positions) - 4
    ):
        reasons.append("no_standing_bow_standing_cycle")
    if (
        excursion > rules.maximum_root_excursion_m
        or foot_excursion > rules.maximum_foot_excursion_m
    ):
        reasons.append("nonstationary_bow")
    if root_drop > rules.maximum_pelvis_drop_m:
        reasons.append("squat_or_pickup_instead_of_bow")
    if not rules.minimum_angle_rad <= angle <= rules.maximum_angle_rad:
        reasons.append("angle_outside_admission")
    speed = np.gradient(pitch_values, 1.0 / HUMAN_FPS)
    outbound_speed = np.gradient(pitch_values[: peak_frame + 1], 1.0 / HUMAN_FPS)
    baseline_pitch = float(np.median(pitch_values[:4]))
    metrics = {
        "pitch_excursion_rad": angle - baseline_pitch,
        "outbound_angular_speed_rad_s": float(np.max(outbound_speed)),
        "upright_threshold_rad": upright_threshold,
        "pitch_rad": angle,
        "angular_speed_rad_s": float(np.max(np.abs(speed))),
        "head_drop_m": float(positions[0, HEAD, 2] - positions[:, HEAD, 2].min()),
        "pelvis_drop_m": root_drop,
        "root_excursion_m": excursion,
        "foot_excursion_m": foot_excursion,
        "duration_s": len(positions) / HUMAN_FPS,
    }
    return metrics, reasons


def select(selection):
    rules = selection.policy.rules
    pitch_values = bow_pitch(selection.positions)
    candidates, _ = find_peaks(
        pitch_values, prominence=rules.minimum_angle_rad, distance=15
    )
    frame_count = len(pitch_values)
    for peak in candidates:
        peak_frame = int(peak)
        upright_threshold = min(
            rules.upright_angle_rad, float(pitch_values[peak_frame]) * 0.35
        )
        standing = np.abs(pitch_values) < upright_threshold
        before = [
            frame
            for frame in range(max(0, peak_frame - 70), peak_frame - 4)
            if standing[frame : frame + 4].all()
        ]
        after = [
            frame
            for frame in range(peak_frame + 4, min(frame_count - 4, peak_frame + 70))
            if standing[frame : frame + 4].all()
        ]
        if not before or not after:
            continue
        start, stop = before[-1], after[0] + 4
        if not 16 <= stop - start <= 120:
            continue
        _, reasons = check_clip(
            selection.positions[start:stop], peak_frame - start, rules
        )
        if not reasons:
            selection.emit(start, stop, metadata={"local_peak_frame": peak_frame - start})


def check(positions, policy, metadata):
    return check_clip(positions, metadata["local_peak_frame"], policy.rules)
