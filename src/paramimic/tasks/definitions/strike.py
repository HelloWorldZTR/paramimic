"""Right punch event excursion in the fixed initial pelvis/heading frame."""

import torch

from paramimic.geometry.skeleton import (
    RIGHT_SHOULDER,
    RIGHT_WRIST,
    hip_frame,
    initial_root_coordinates,
)

from ..task import Task


def event_peak(sample):
    """Locate the punch using arm-relative velocity, independently of its command."""
    forward, _ = hip_frame(sample)
    relative = sample[:, RIGHT_WRIST] - sample[:, RIGHT_SHOULDER]
    smooth = 0.25 * relative[:-2] + 0.5 * relative[1:-1] + 0.25 * relative[2:]
    velocity = (smooth[2:] - smooth[:-2]) * 10
    speed = (velocity[:, :2] * forward[2:-2]).sum(-1)
    return int(speed.detach().argmax()) + 2


def event_excursion(positions, peak_frames):
    """Measure each selected event's scalar forward wrist travel in the initial frame."""
    forward = initial_root_coordinates(positions, RIGHT_WRIST)[..., 0]
    results = []
    for sample, peak in zip(forward, peak_frames):
        begin, end = max(0, peak - 12), min(len(sample), peak + 10)
        results.append(
            (sample[peak:end].max() - sample[begin : peak + 1].min()).clamp_min(0)
        )
    return torch.stack(results)


def measure(positions):
    """Detect and score a punch without a target-dependent event or moving origin."""
    peaks = [event_peak(sample) for sample in positions]
    return event_excursion(positions, peaks)


TASK = Task(
    "strike",
    "Standing right straight punch with retraction; scalar event-window forward wrist excursion in the fixed initial pelvis/heading frame, including shoulder and body translation.",
    "m",
    ((0.33, 0.88),),
    measure,
    prompts=(
        "A person stands and throws a right straight punch, then retracts the hand.",
        "A standing person punches forward with the right hand and pulls it back.",
        "A person performs a right-handed straight punch from standing and returns the hand.",
    ),
    text_parts=("action", "right_arm"),
    frame_bounds=(40, 40),
)
