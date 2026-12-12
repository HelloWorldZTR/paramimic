"""Run the paper command grid with the same adapter and DDIM sampler as inference."""

from collections import defaultdict
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np
import torch

from paramimic.data.io import read_jsonl
from paramimic.data.text import text_batch
from paramimic.inference import sample_controlled
from paramimic.tasks import get_task
from paramimic.tasks.commands import measure_positions

from .metrics import (
    SCORE_NAMES,
    command_scores,
    mean_scores,
    motion_quality,
    quality_summary,
)


def write_report(output, report):
    """Write the full report and a flat table of task, parameter and mean scores."""
    (output / "metrics.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(
            stream, ["task", "parameter", *SCORE_NAMES], extrasaction="ignore"
        )
        writer.writeheader()
        for name, scores in report["tasks"].items():
            writer.writerow(dict(task=name, parameter="all", **scores))
            for parameter, values in scores["parameters"].items():
                writer.writerow(dict(task=name, parameter=parameter, **values))
        for summary in ("task_mean", "parameter_mean"):
            writer.writerow(dict(task=summary, **report[summary]))


def evaluate_task(model, skeleton, templates, task, rows, config, output):
    """Sweep commands with shared noise per prompt and seed, retaining only measurements."""
    device = model.mean.device
    frames = [row["frames"] for row in rows]
    targets = torch.tensor([row["command"] for row in rows], dtype=torch.float32)
    commands = torch.nn.functional.pad(targets, (0, 3 - task.dimensions)).to(device)
    prompt_indices = range(len(task.prompts))
    measured = np.empty(
        (len(prompt_indices), len(config.seeds), len(rows), task.dimensions),
        dtype=np.float32,
    )
    quality = defaultdict(list)
    # A turn sweep has variable durations. Pad every slice to the same noise shape.
    pad_to = max(frames)
    for prompt, seed_index in product(prompt_indices, range(len(config.seeds))):
        seed = config.seeds[seed_index]
        for start in range(0, len(rows), config.batch_size):
            selection = slice(start, start + config.batch_size)
            lengths = frames[selection]
            count = len(lengths)
            batch = text_batch(
                [task.name] * count,
                templates,
                lengths,
                [prompt] * count,
                device,
                pad_to=pad_to,
            )
            batch["quantity"] = commands[selection]
            motion = sample_controlled(model, batch, [seed] * count, config.ddim_steps)
            positions = skeleton(motion)
            actual = measure_positions(positions, batch["task"], batch["lengths"])
            measured[prompt, seed_index, selection] = (
                actual[:, : task.dimensions].cpu().numpy()
            )
            for name, values in motion_quality(positions, batch["mask"]).items():
                quality[name].append(values.cpu())

    np.savez(
        output / f"{task.name}.npz",
        commands=targets.numpy(),
        frames=frames,
        seeds=list(config.seeds),
        measured=measured,
    )
    scores = command_scores(task, targets.numpy(), measured)
    scores["motion_quality"] = quality_summary(quality)
    return scores


@torch.inference_mode()
def run_benchmark(model, skeleton, templates, tasks, config, output):
    """Report the paper's task mean and the parameter mean used to select adapters."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    grids = defaultdict(list)
    for row in read_jsonl(config.commands):
        grids[row["task"]].append(row)

    was_training = model.training
    model.eval()
    results = {}
    for name in tasks:
        results[name] = evaluate_task(
            model, skeleton, templates, get_task(name), grids[name], config, output
        )
        print(f"{name}: nMAE={results[name]['nmae']:.5f}", flush=True)
    model.train(was_training)

    report = dict(
        task_mean=mean_scores(results.values()),
        parameter_mean=mean_scores(
            parameter
            for task in results.values()
            for parameter in task["parameters"].values()
        ),
        tasks=results,
    )
    write_report(output, report)
    print(
        f"Task mean: {report['task_mean']}\nParameter mean: {report['parameter_mean']}",
        flush=True,
    )
    return report
