# Adapted from SuperMimic-Reproduced (https://github.com/CuboiLeo/SuperMimic-Reproduced, commit ba61053)
# Copyright (c) 2026 Yuxi Liu
# Licensed under the MIT License (see licenses/SuperMimic-Reproduced.txt).

"""Gradient averaging when the caller has initialized a process group."""

import torch
import torch.distributed as dist


def world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


@torch.no_grad()
def allreduce_grads(module: torch.nn.Module) -> None:
    """Average gradients across ranks (flattened into one buffer per dtype)."""
    if world_size() == 1:
        return
    grads = [p.grad for p in module.parameters() if p.grad is not None]
    if not grads:
        return
    flat = torch.cat([g.reshape(-1) for g in grads])
    dist.all_reduce(flat, op=dist.ReduceOp.AVG)
    offset = 0
    for g in grads:
        n = g.numel()
        g.copy_(flat[offset : offset + n].view_as(g))
        offset += n
