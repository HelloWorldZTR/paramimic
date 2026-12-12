"""Resumable task-balanced batch sampler for multi-task motion training."""

import random


class TaskBalancedSampler:
    """Visit every task once per cycle, including cycles spanning two batches."""

    def __init__(self, groups, seed):
        self.groups = groups
        self.random = random.Random(seed)
        self.pending = []

    def batch(self, batch_size):
        """Return ``batch_size`` row indices, continuing any unfinished task cycle."""
        indices = []
        for _ in range(batch_size):
            if not self.pending:
                self.pending = sorted(self.groups)
                self.random.shuffle(self.pending)
            task_index = self.pending.pop()
            indices.append(self.random.choice(self.groups[task_index]))
        return indices

    def state_dict(self):
        return dict(random=self.random.getstate(), pending=list(self.pending))

    def load_state_dict(self, state):
        self.random.setstate(state["random"])
        self.pending = list(state["pending"])
