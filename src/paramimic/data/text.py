"""Build padded text conditions for supervised training and sampling."""

import torch
from torch.nn import functional

from paramimic.tasks import get_task


def text_batch(task_names, templates, lengths, prompt_indices, device, *, pad_to=None):
    """Expand prompt templates into padded text conditions.

    Args:
        task_names: One task name per example, indexing ``templates``.
        templates: Per-task global text (512) and local text/mask (1, 408).
        lengths: Number of valid motion frames per example.
        prompt_indices: Selected prompt variant for each example.
        device: Destination device for every returned tensor.
        pad_to: Fixed frame count for comparable noise across benchmark batches.

    Returns:
        A batch dictionary with local/local_mask [batch, frames, 408], tx
        [batch, 512], frame mask [batch, frames], lengths and prompt indices.
    """
    lengths = torch.as_tensor(lengths, device=device)
    frames = int(lengths.max()) if pad_to is None else pad_to
    local = []
    masks = []
    texts = []
    for name, length, prompt_index in zip(task_names, lengths.tolist(), prompt_indices):
        variants = templates[name]
        local.append(
            functional.pad(
                torch.as_tensor(variants["local"][prompt_index]).expand(length, -1),
                (0, 0, 0, frames - length),
            )
        )
        masks.append(
            functional.pad(
                torch.as_tensor(variants["local_mask"][prompt_index]).expand(
                    length, -1
                ),
                (0, 0, 0, frames - length),
            )
        )
        texts.append(torch.as_tensor(variants["tx"][prompt_index]))
    result = dict(
        local=torch.stack(local).float().to(device),
        local_mask=torch.stack(masks).float().to(device),
        tx=torch.stack(texts).float().to(device),
        lengths=lengths,
        mask=torch.arange(frames, device=device)[None] < lengths[:, None],
        prompt_indices=torch.tensor(prompt_indices, device=device),
    )
    result["task"] = torch.tensor(
        [get_task(name).index for name in task_names], device=device
    )
    return result


def read_task_templates(archive, name):
    """Read one task's frozen prompt variants from the shared tensor archive."""
    return {key: archive[f"{name}/{key}"] for key in ("tx", "local", "local_mask")}
