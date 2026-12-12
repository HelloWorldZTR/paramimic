"""Task command bounds, normalization, and padded batch command measurement."""

import torch

from .registry import TASK_NAMES, get_task

DIMENSIONS = tuple(get_task(name).dimensions for name in TASK_NAMES)
COMMAND_BOUNDS = tuple(
    tuple(
        get_task(name).bounds[slot] if slot < get_task(name).dimensions else (0.0, 1.0)
        for slot in range(3)
    )
    for name in TASK_NAMES
)


def dimension_mask(task_indices: torch.Tensor) -> torch.Tensor:
    """Return a [batch, 3] boolean mask marking active command dimensions."""
    dimensions = task_indices.new_tensor(DIMENSIONS)[task_indices]
    return torch.arange(3, device=task_indices.device)[None] < dimensions[:, None]


def command_bounds(commands: torch.Tensor, task_indices: torch.Tensor) -> torch.Tensor:
    """Return [batch, 3, 2] physical lower/upper bounds for each task in the batch."""
    return commands.new_tensor(COMMAND_BOUNDS)[task_indices]


def normalized_commands(
    commands: torch.Tensor, task_indices: torch.Tensor
) -> torch.Tensor:
    """Map [batch, 3] physical commands into [-1, 1] per active slot, zeroing inactive slots."""
    bounds = command_bounds(commands, task_indices)
    normalized = (
        2 * (commands - bounds[..., 0]) / (bounds[..., 1] - bounds[..., 0]) - 1
    ).clamp(-5, 5)
    return normalized * dimension_mask(task_indices)


def measure_commands(
    skeleton, motion: torch.Tensor, task_indices: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """Run one padding-safe FK pass and measure physical commands for each task."""
    frame_indices = torch.arange(motion.shape[1], device=motion.device)[None]
    frame_indices = torch.minimum(frame_indices, lengths[:, None] - 1)
    positions = skeleton(motion.gather(1, frame_indices[..., None].expand_as(motion)))
    return measure_positions(positions, task_indices, lengths)


def measure_positions(
    positions: torch.Tensor, task_indices: torch.Tensor, lengths: torch.Tensor
) -> torch.Tensor:
    """Measure physical commands from the valid joint trajectories in a batch."""
    groups = {}
    for sample_index, (task_index, frames) in enumerate(
        torch.stack([task_indices, lengths], 1).tolist()
    ):
        groups.setdefault((task_index, frames), []).append(sample_index)
    output = positions.new_zeros(len(positions), 3)
    for (task_index, frames), indices in groups.items():
        task = get_task(TASK_NAMES[task_index])
        values = task.measure_positions(positions[indices, :frames]).reshape(
            len(indices), task.dimensions
        )
        output[indices, : task.dimensions] = values
    return output
