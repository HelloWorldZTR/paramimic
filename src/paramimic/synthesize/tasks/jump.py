"""Two-foot vertical jump event discovery and kinematic admission."""

import numpy as np

from paramimic.geometry.skeleton import (
    LEFT_ANKLE,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_FOOT,
    PELVIS,
    RIGHT_ANKLE,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_FOOT,
)
from paramimic.synthesize.common.signals import (
    foot_heights,
    hip_axes,
    joint_angle_deg,
    overlaps,
    runs,
    torso_tilt,
)


def propose_windows(positions, rules):
    """Locate shared flight spans and bound each by bilateral support."""
    feet = foot_heights(positions)
    floor = np.quantile(feet, 0.1, axis=0)
    clearance = feet - floor
    both_air = (clearance > rules.flight_clearance_m).all(axis=1)
    both_support = (clearance < rules.contact_clearance_m).all(axis=1)
    windows = []
    for flight_start, flight_stop in runs(both_air):
        if (
            not rules.minimum_flight_frames
            <= flight_stop - flight_start
            <= rules.maximum_flight_frames
        ):
            continue
        previous_flight_end = max(
            [0] + [stop for _, stop in runs(both_air[:flight_start])]
        )
        preceding = [
            frame
            for frame in range(
                max(previous_flight_end, flight_start - rules.context_frames),
                flight_start - rules.support_frames + 1,
            )
            if both_support[frame : frame + rules.support_frames].all()
        ]
        following = [
            frame
            for frame in range(
                flight_stop,
                min(
                    len(feet) - rules.support_frames + 1,
                    flight_stop + rules.context_frames,
                ),
            )
            if both_support[frame : frame + rules.support_frames].all()
        ]
        if not preceding or not following:
            continue
        # Start near upright before countermovement; jump height uses frame 0.
        start = max(preceding, key=lambda frame: float(positions[frame, PELVIS, 2]))
        stop = following[-1] + rules.support_frames
        # Do not include the next flight in a repeated hopping sequence.
        later_flights = np.flatnonzero(both_air[flight_stop:stop])
        if len(later_flights):
            stop = flight_stop + int(later_flights[0])
        if not rules.minimum_clip_frames <= stop - start <= rules.maximum_clip_frames:
            continue
        windows.append((int(start), int(stop), int(flight_start), int(flight_stop)))
    return windows


def check_clip(positions, rules):
    """Validate single bilateral jump takeoff, flight, and stationary landing."""
    feet = foot_heights(positions)
    support = rules.support_frames
    start_floor = np.median(feet[:support], axis=0)
    end_floor = np.median(feet[-support:], axis=0)
    floor = (start_floor + end_floor) / 2
    clearance = feet - floor
    flight_runs = runs((clearance > rules.flight_clearance_m).all(axis=1))
    sustained = [
        (start, stop)
        for start, stop in flight_runs
        if stop - start >= rules.minimum_flight_frames
    ]
    failures = []
    if not rules.minimum_clip_frames <= len(positions) <= rules.maximum_clip_frames:
        failures.append("invalid_unpadded_clip_length")
    root_height = positions[:, PELVIS, 2]
    _, forward, heading = hip_axes(positions)
    feet_difference = positions[:, LEFT_ANKLE, :2] - positions[:, RIGHT_ANKLE, :2]
    separation = np.linalg.norm(feet_difference, axis=1)
    knees = np.stack(
        [
            joint_angle_deg(positions, LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
            joint_angle_deg(positions, RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
        ],
        axis=-1,
    )
    metrics = {
        "root_rise_m": float(root_height.max() - root_height[0]),
        "floor_height_difference_m": float(np.abs(end_floor - start_floor).max()),
        "support_foot_height_difference_m": float(
            max(abs(start_floor[0] - start_floor[1]), abs(end_floor[0] - end_floor[1]))
        ),
        "endpoint_root_height_difference_m": float(
            abs(root_height[-support:].mean() - root_height[:support].mean())
        ),
        "heading_change_rad": float(np.ptp(heading)),
        "maximum_torso_tilt_rad": float(torso_tilt(positions).max()),
        "foot_separation_change_m": float(np.ptp(separation)),
        "maximum_foot_forward_difference_m": float(
            np.abs((feet_difference * forward).sum(axis=1)).max()
        ),
        "horizontal_displacement_m": float(
            np.linalg.norm(positions[-1, PELVIS, :2] - positions[0, PELVIS, :2])
        ),
        "root_endpoint_offset_m": float(
            np.linalg.norm(
                positions[-support:, PELVIS, :2].mean(axis=0)
                - positions[:support, PELVIS, :2].mean(axis=0)
            )
        ),
        "root_horizontal_excursion_m": float(
            np.linalg.norm(
                positions[:, PELVIS, :2]
                - positions[:support, PELVIS, :2].mean(axis=0),
                axis=1,
            ).max()
        ),
        "flight_count": len(sustained),
        "takeoff_difference_frames": None,
        "landing_difference_frames": None,
        "start_knee_angle_deg": float(knees[:support].mean(axis=0).min()),
        "end_knee_angle_deg": float(knees[-support:].mean(axis=0).min()),
    }
    if len(sustained) != 1:
        failures.append("not_exactly_one_bilateral_flight")
    else:
        flight_start, flight_stop = sustained[0]
        onsets = []
        landings = []
        for foot in range(2):
            candidates = [
                (start, stop)
                for start, stop in runs(clearance[:, foot] > rules.contact_clearance_m)
                if start <= flight_start and stop >= flight_stop
            ]
            if not candidates:
                failures.append("missing_continuous_foot_flight")
                break
            onsets.append(candidates[0][0])
            landings.append(candidates[0][1])
        if len(onsets) == 2:
            metrics["takeoff_difference_frames"] = int(abs(onsets[0] - onsets[1]))
            metrics["landing_difference_frames"] = int(abs(landings[0] - landings[1]))
            if (
                max(
                    metrics["takeoff_difference_frames"],
                    metrics["landing_difference_frames"],
                )
                > rules.maximum_foot_timing_difference_frames
            ):
                failures.append("asynchronous_takeoff_or_landing")
            foot_xy = (
                positions[:, [LEFT_ANKLE, RIGHT_ANKLE], :2]
                + positions[:, [LEFT_FOOT, RIGHT_FOOT], :2]
            ) / 2
            start_xy = foot_xy[:support].mean(axis=0)
            takeoff = min(onsets)
            landed = max(landings)
            before_xy = (
                foot_xy[max(0, takeoff - support) : takeoff].mean(axis=0)
                if takeoff
                else start_xy
            )
            landing_xy = (
                foot_xy[landed : landed + support].mean(axis=0)
                if landed < len(positions)
                else foot_xy[-support:].mean(axis=0)
            )
            recovery_xy = foot_xy[-support:].mean(axis=0)
            checkpoints = (before_xy, landing_xy, recovery_xy)
            metrics["landing_center_offset_m"] = float(
                max(
                    np.linalg.norm(point.mean(axis=0) - start_xy.mean(axis=0))
                    for point in checkpoints
                )
            )
            metrics["each_foot_landing_offset_m"] = float(
                max(
                    np.linalg.norm(point - start_xy, axis=1).max()
                    for point in checkpoints
                )
            )
            metrics["flight_landing_center_offset_m"] = float(
                np.linalg.norm(landing_xy.mean(axis=0) - before_xy.mean(axis=0))
            )
            metrics["flight_each_foot_landing_offset_m"] = float(
                np.linalg.norm(landing_xy - before_xy, axis=1).max()
            )
            for metric, maximum in (
                ("landing_center_offset_m", rules.maximum_landing_center_offset_m),
                (
                    "flight_landing_center_offset_m",
                    rules.maximum_landing_center_offset_m,
                ),
                (
                    "each_foot_landing_offset_m",
                    rules.maximum_each_foot_landing_offset_m,
                ),
                (
                    "flight_each_foot_landing_offset_m",
                    rules.maximum_each_foot_landing_offset_m,
                ),
            ):
                if metrics[metric] > maximum:
                    failures.append(metric + "_above_limit")
        if not flight_start <= int(root_height.argmax()) < flight_stop:
            failures.append("root_peak_outside_bilateral_flight")
        metrics["flight_frames"] = int(flight_stop - flight_start)
        if metrics["flight_frames"] > rules.maximum_flight_frames:
            failures.append("implausibly_long_flight")
        metrics["flight_start"] = int(flight_start)
        metrics["flight_stop"] = int(flight_stop)
        metrics["airborne_foot_height_difference_m"] = float(
            np.abs(
                feet[flight_start:flight_stop, 0] - feet[flight_start:flight_stop, 1]
            ).max()
        )
        if (
            metrics["airborne_foot_height_difference_m"]
            > rules.maximum_airborne_foot_height_difference_m
        ):
            failures.append("asymmetric_leg_lift_in_flight")
    if metrics["start_knee_angle_deg"] < rules.minimum_start_knee_angle_deg:
        failures.append("crop_starts_crouched")
    if metrics["end_knee_angle_deg"] < rules.minimum_end_knee_angle_deg:
        failures.append("crop_ends_before_landing_recovery")
    if (
        not (np.abs(clearance[:support]) < rules.contact_clearance_m).all()
        or not (np.abs(clearance[-support:]) < rules.contact_clearance_m).all()
    ):
        failures.append("missing_bilateral_support_at_endpoints")
    if metrics["root_rise_m"] < rules.minimum_root_rise_m:
        failures.append("insufficient_actual_root_rise")
    for metric, maximum in (
        ("root_endpoint_offset_m", rules.maximum_root_endpoint_offset_m),
        ("root_horizontal_excursion_m", rules.maximum_root_horizontal_excursion_m),
        ("floor_height_difference_m", rules.maximum_floor_height_difference_m),
        (
            "support_foot_height_difference_m",
            rules.maximum_support_foot_height_difference_m,
        ),
        (
            "endpoint_root_height_difference_m",
            rules.maximum_endpoint_root_height_difference_m,
        ),
        ("heading_change_rad", rules.maximum_heading_change_rad),
        ("maximum_torso_tilt_rad", rules.maximum_torso_tilt_rad),
        ("foot_separation_change_m", rules.maximum_foot_separation_change_m),
        ("maximum_foot_forward_difference_m", rules.maximum_foot_forward_difference_m),
    ):
        if metrics[metric] > maximum:
            failures.append(metric + "_above_limit")
    return metrics, failures


def select(selection):
    seen_flights = []
    rules = selection.policy.rules
    for begin, end, flight_start, flight_stop in propose_windows(
        selection.positions, rules
    ):
        if overlaps(flight_start, flight_stop, seen_flights):
            continue
        positions = selection.forward_kinematics(selection.motion[begin:end])
        _, reasons = check_clip(positions, rules)
        if not reasons and selection.emit(
            begin, end, duplicate_fraction=1.01, positions=positions, checked=True
        ):
            seen_flights.append((flight_start, flight_stop))


def check(positions, policy, metadata):
    return check_clip(positions, policy.rules)
