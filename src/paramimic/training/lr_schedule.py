"""Optimizer learning-rate schedules indexed by completed training updates."""

import math

from torch.optim.lr_scheduler import LRScheduler


class WarmupCosineLR(LRScheduler):
    """Linear warmup followed by cosine decay over the full planned run."""

    def __init__(
        self,
        optimizer,
        total_steps,
        warmup_ratio=0.02,
        warmup_steps=None,
        min_lr_ratio=0.1,
    ):
        if total_steps < 1:
            raise ValueError("total_steps must be positive")
        if not 0 <= warmup_ratio < 1 or not 0 <= min_lr_ratio <= 1:
            raise ValueError("Invalid warmup_ratio or min_lr_ratio")
        self.total_steps = int(total_steps)
        self.warmup_steps = (
            int(total_steps * warmup_ratio)
            if warmup_steps is None
            else int(warmup_steps)
        )
        if not 0 <= self.warmup_steps < total_steps:
            raise ValueError("warmup_steps must be in [0, total_steps)")
        self.min_lr_ratio = min_lr_ratio
        super().__init__(optimizer)

    def get_lr(self):
        """Return the LR for the next optimizer update, clamped at the horizon."""
        update = min(self.last_epoch + 1, self.total_steps)
        if update <= self.warmup_steps:
            factor = update / self.warmup_steps
        else:
            decay_start = max(1, self.warmup_steps)
            progress = (update - decay_start) / max(1, self.total_steps - decay_start)
            factor = (
                self.min_lr_ratio
                + (1 - self.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
            )
        return [base_lr * factor for base_lr in self.base_lrs]


class ConstantLR(LRScheduler):
    """Fixed optimizer LR for schedule ablations, with normal checkpoint state."""

    def __init__(self, optimizer, total_steps):
        self.total_steps = total_steps
        super().__init__(optimizer)

    def get_lr(self):
        return list(self.base_lrs)
