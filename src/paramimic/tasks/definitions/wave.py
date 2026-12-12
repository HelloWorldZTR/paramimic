"""Standing right-hand greeting; body-relative lateral wrist P5-P95 half range."""

import torch

from ..task import Task


def measure(positions):
    lateral = positions[:, :, 16] - positions[:, :, 17]
    lateral = lateral / lateral.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    center = (positions[:, :, 16] + positions[:, :, 17]) / 2
    wrists = positions[:, :, [20, 21]] - center[:, :, None]
    projected = (wrists * lateral[:, :, None]).sum(-1)
    amplitudes = (
        torch.quantile(projected, 0.95, dim=1) - torch.quantile(projected, 0.05, dim=1)
    ) / 2
    return amplitudes[:, 1]


TASK = Task(
    "wave",
    "Standing right-hand greeting; body-relative lateral wrist P5-P95 half range.",
    "m",
    ((0.035, 0.26),),
    measure,
    prompts=(
        "A person stands steadily and waves the right hand while keeping the left hand quiet.",
        "A standing person waves the right hand from side to side with the left hand still.",
        "A person stays in place and greets someone by waving the right hand.",
    ),
    text_parts=("action", "right_arm"),
    frame_bounds=(40, 120),
)
