"""Human-stage command accuracy and kinematic diagnostics."""

import numpy as np
import torch

from paramimic.geometry.skeleton import HUMAN_FPS, LEFT_FOOT, RIGHT_FOOT

SCORE_NAMES = ("nmae", "r2", "success_5", "success_10")
COMPONENT_NAMES = {"turn": ("angle", "radius"), "reach": ("x", "y", "z")}


def mean_scores(records):
    """Give each task or each physical parameter one vote, independent of grid size."""
    records = list(records)
    result = {}
    for metric in SCORE_NAMES:
        values = [row[metric] for row in records]
        result[metric] = None if None in values else float(np.mean(values))
    return result


def command_scores(task, targets, measured):
    """Score [prompt, seed, command, component] responses before averaging."""
    targets = np.asarray(targets, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    spans = np.ptp(np.asarray(task.bounds), axis=1)
    errors = np.abs(measured - targets) / spans
    # Repeated trials share the same targets, so their target variance is unchanged.
    variance = targets.var(axis=0)
    mse = np.square(measured - targets).mean(axis=(0, 1, 2))
    parameters = {}
    names = COMPONENT_NAMES.get(task.name, (task.name,))
    for index, name in enumerate(names):
        error = errors[..., index]
        parameters[name] = dict(
            nmae=float(error.mean()),
            r2=float(1 - mse[index] / variance[index]) if variance[index] else None,
            success_5=float((error <= 0.05).mean()),
            success_10=float((error <= 0.10).mean()),
        )

    # The paper's task success requires every active component to pass together.
    scores = mean_scores(parameters.values())
    worst_error = errors.max(axis=-1)
    scores["success_5"] = float((worst_error <= 0.05).mean())
    scores["success_10"] = float((worst_error <= 0.10).mean())
    return dict(**scores, parameters=parameters, samples=worst_error.size)


def sample_mean(values, mask):
    """Average valid observations per clip. No contact yields an undefined mean."""
    dimensions = tuple(range(1, values.ndim))
    return values.float().masked_fill(~mask, torch.nan).nanmean(dimensions)


def motion_quality(positions, mask):
    """Measure toe contact, ground penetration and joint acceleration at 20 Hz."""
    toes = positions[:, :, [LEFT_FOOT, RIGHT_FOOT]]
    heights = toes[..., 2]
    valid = mask[..., None]
    # Both ends of a contact interval must lie within 5 cm of the ground.
    contact = (heights[:, :-1] < 0.05) & (heights[:, 1:] < 0.05) & valid[:, 1:]
    velocity = toes.diff(dim=1) * HUMAN_FPS
    acceleration = positions.diff(n=2, dim=1) * HUMAN_FPS**2
    return dict(
        foot_skating_ratio=sample_mean(velocity.norm(dim=-1) > 0.2, contact),
        contact_horizontal_speed_m_s=sample_mean(
            velocity[..., :2].norm(dim=-1), contact
        ),
        contact_coverage=sample_mean(contact, valid[:, 1:]),
        foot_penetration_ratio=sample_mean(heights < -0.02, valid),
        foot_penetration_depth_m=sample_mean((-heights).clamp_min(0), valid),
        joint_acceleration_rms_m_s2=sample_mean(
            acceleration.square().sum(-1), valid[:, 2:]
        ).sqrt(),
    )


def quality_summary(batches):
    """Average per-clip statistics, omitting airborne clips from contact means."""
    result = {}
    for name, pieces in batches.items():
        values = torch.cat(pieces)
        valid = values[~values.isnan()]
        result[name] = dict(
            mean=float(valid.mean()) if len(valid) else None, valid_samples=len(valid)
        )
    return result
