"""Find task-specific candidate windows and measure the exact clips after cropping."""

from importlib import import_module

import numpy as np
import torch

from .common.signals import overlaps


class GeneratedSelection:
    def __init__(self, task, motion, skeleton, policy):
        self.task = task
        self.task_name = task.name
        self.motion = motion
        self.skeleton = skeleton
        self.policy = policy
        self.positions = self.forward_kinematics(motion)
        self.occupied = []
        self.rows = []
        self.adapter = import_module(f"paramimic.synthesize.tasks.{task.name}")

    def forward_kinematics(self, motion):
        return self.skeleton(torch.from_numpy(motion)[None])[0].numpy()

    def emit(
        self,
        start,
        stop,
        metadata=None,
        *,
        duplicate_fraction=0.5,
        positions=None,
        checked=False,
    ):
        """Keep a window only after checking and measuring its own physical poses."""
        start, stop = int(start), int(stop)
        if not self.task.frame_bounds[0] <= stop - start <= self.task.frame_bounds[1]:
            return False
        if overlaps(start, stop, self.occupied, fraction=duplicate_fraction):
            return False
        clip = self.motion[start:stop]
        if positions is None:
            positions = self.forward_kinematics(clip)
        if not checked:
            _, reasons = self.adapter.check(positions, self.policy, metadata or {})
            if reasons:
                return False
        quantity = self.task.measure_positions(torch.from_numpy(positions)[None])
        quantity = quantity.reshape(self.task.dimensions).numpy()
        if not self.task.accepts(quantity, len(clip)):
            return False
        self.rows.append((start, stop, quantity))
        self.occupied.append((start, stop))
        return True


def recover_validated_window(selection, stride=5, metadata=None):
    """Fallback grid scan when event-based proposal emits no valid clip."""
    if selection.rows:
        return
    minimum, maximum = selection.task.frame_bounds
    maximum = min(maximum, len(selection.motion))
    if maximum < minimum:
        return
    lengths = sorted(set(range(minimum, maximum + 1, 10)) | {maximum}, reverse=True)
    for length in lengths:
        last_start = len(selection.motion) - length
        starts = sorted(set(range(0, last_start + 1, stride)) | {last_start})
        for start in starts:
            if selection.emit(start, start + length, metadata=metadata):
                return


def select_generated(task, motion, skeleton, policy):
    if not np.isfinite(motion).all():
        return []
    selection = GeneratedSelection(task, motion, skeleton, policy)
    selection.adapter.select(selection)
    return selection.rows
