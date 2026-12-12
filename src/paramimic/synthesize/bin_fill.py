"""Track which physical parameter bins the training clips already cover."""

import json
from pathlib import Path

import numpy as np

from paramimic.tasks import get_task


class BinCounts:
    """Count marginal bins independently for every physical parameter of a task."""

    def __init__(self, task, bins, target):
        bounds = np.asarray(task.bounds)
        self.edges = np.linspace(bounds[:, 0], bounds[:, 1], bins + 1).T
        self.counts = np.zeros((task.dimensions, bins), dtype=int)
        self.target = target

    def locations(self, quantity):
        for axis, (value, edges) in enumerate(zip(quantity.reshape(-1), self.edges)):
            if edges[0] <= value <= edges[-1]:
                index = min(
                    np.searchsorted(edges, value, side="right") - 1, len(edges) - 2
                )
                yield axis, index

    def count(self, quantity):
        for axis, index in self.locations(quantity):
            self.counts[axis, index] += 1

    def benefit(self, quantity):
        """Count how many underfilled bins the candidate would increment."""
        locations = list(self.locations(quantity))
        if len(locations) != len(self.edges):
            return 0
        return sum(self.counts[axis, index] < self.target for axis, index in locations)

    def full(self):
        return bool((self.counts >= self.target).all())

    def missing(self):
        return np.maximum(self.target - self.counts, 0).tolist()


def training_bin_counts(train_dataset, tasks, bins, target):
    """Initialize quota counts directly from existing portable train quantities."""
    root = Path(train_dataset)
    index = json.loads((root / "portable.json").read_text())
    counts = {name: BinCounts(get_task(name), bins, target) for name in tasks}
    for episode in index["episodes"]:
        name = episode["task"]
        if name not in counts or episode["split"] != "train":
            continue
        with np.load(root / episode["motion"], allow_pickle=False) as clip:
            counts[name].count(clip["quantity"])
    return counts
