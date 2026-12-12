"""Step timing and resumable window metric aggregation for motion training."""

from copy import deepcopy
from time import perf_counter

import torch

from paramimic.tasks import TASK_NAMES


class StepTimer:
    """Measure completed training work, excluding checkpoint I/O and logging."""

    def __init__(self, device):
        self.device = torch.device(device)

    def synchronize(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def start(self):
        self.synchronize()
        self.started = perf_counter()

    def elapsed(self):
        self.synchronize()
        return perf_counter() - self.started


class TrainingMetricsAccumulator:
    """Average optimizer steps and retain unfinished windows across checkpoints."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.steps = 0
        self.samples = 0
        self.seconds = 0.0
        self.sums = {}
        self.groups = {"tasks": {}, "sources": {}}
        self.weights = {}
        self.last_learning_rate = 0.0
        self.max_grad_norm = 0.0

    def state_dict(self):
        return deepcopy(vars(self))

    def load_state_dict(self, state):
        self.__dict__.update(deepcopy(state))

    def update(self, loss, metrics, batch, learning_rate, grad_norm, clip, seconds):
        """Accumulate one batch, using the LR captured before optimizer.step()."""
        batch_size = len(batch["lengths"])
        self.steps += 1
        self.samples += batch_size
        self.seconds += seconds
        self.weights = metrics.weights
        self.last_learning_rate = float(learning_rate)
        grad_norm = float(grad_norm)
        clip_scale = min(1.0, clip / (grad_norm + 1e-6))
        values = dict(
            loss=float(loss.detach()),
            **{name: float(value) for name, value in metrics.items()},
            grad_norm=grad_norm,
            clip_fraction=float(clip_scale < 1.0),
            clip_scale=clip_scale,
            optimizer_lr_mean=self.last_learning_rate,
        )
        for name, value in values.items():
            self.sums[name] = self.sums.get(name, 0.0) + value
        self.max_grad_norm = max(self.max_grad_norm, grad_norm)

        statistics = (
            torch.stack(
                [
                    torch.stack((term.numerator, term.denominator))
                    for term in metrics.statistics.values()
                ]
            )
            .cpu()
            .double()
        )
        labels = {
            "sources": batch["source"],
            "tasks": [TASK_NAMES[index] for index in batch["task"].tolist()],
        }
        for category, names in labels.items():
            for group_name in sorted(set(names)):
                selected = torch.tensor([name == group_name for name in names])
                group = self.groups[category].setdefault(
                    group_name, dict(samples=0, terms={}, contributions={})
                )
                group["samples"] += int(selected.sum())
                for term_index, term_name in enumerate(metrics):
                    numerator, denominator = (
                        statistics[term_index, :, selected].sum(1).tolist()
                    )
                    totals = group["terms"].setdefault(term_name, [0.0, 0.0])
                    totals[0] += numerator
                    totals[1] += denominator
                    contribution = numerator / max(
                        1.0, float(statistics[term_index, 1].sum())
                    )
                    group["contributions"][term_name] = (
                        group["contributions"].get(term_name, 0.0)
                        + self.weights[term_name] * contribution
                    )

    def flush(self, step):
        """Return a JSON-ready window and reset counters after building it."""
        entry = {name: value / self.steps for name, value in self.sums.items()}
        entry.update(
            step=step,
            window_start=step - self.steps + 1,
            window_steps=self.steps,
            samples=self.samples,
            step_seconds=self.seconds / self.steps,
            samples_per_second=self.samples / self.seconds,
            grad_norm_max=self.max_grad_norm,
            optimizer_lr=self.last_learning_rate,
            weighted={
                name: entry[name] * weight for name, weight in self.weights.items()
            },
        )
        for category, groups in self.groups.items():
            entry[category] = {}
            for group_name, group in groups.items():
                terms = {
                    name: numerator / max(1.0, denominator)
                    for name, (numerator, denominator) in group["terms"].items()
                }
                weighted = {
                    name: value * self.weights[name] for name, value in terms.items()
                }
                contributions = {
                    name: value / self.steps
                    for name, value in group["contributions"].items()
                }
                entry[category][group_name] = dict(
                    samples=group["samples"],
                    sample_fraction=group["samples"] / self.samples,
                    loss=sum(weighted.values()),
                    **terms,
                    weighted=weighted,
                    contribution=sum(contributions.values()),
                    contribution_terms=contributions,
                )
        self.reset()
        return entry
