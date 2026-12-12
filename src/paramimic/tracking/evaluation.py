"""Measure command accuracy on completed simulator rollouts using ParaMimic tasks."""

import json
from pathlib import Path

import numpy as np
import torch

from paramimic.g1 import REFERENCE_FPS, aligned_human_positions, load_reference
from paramimic.data.io import read_index_jsonl
from paramimic.geometry.skeleton import HUMAN_FPS
from paramimic.tasks import get_task

from .inference import Tracker, write_rollout


def evaluate(config):
    tracker = Tracker(config)
    output = Path(config.output).expanduser()
    records = []
    for index, record in enumerate(read_index_jsonl(config.index)):
        task = get_task(record["task"])
        command = np.asarray(record["command"], dtype=float)
        if command.shape != (task.dimensions,) or not np.isfinite(command).all():
            raise ValueError(
                f"{task.name} needs {task.dimensions} finite command values"
            )
        reference, file_scale = load_reference(record["path"])
        scale = record.get("scale", file_scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{record['path']} needs a positive SMPL-to-G1 scale")
        last_frame = (len(reference.qpos) - 1) * HUMAN_FPS // REFERENCE_FPS
        frames = record.get("human_frames", last_frame + 1)
        if not 2 <= frames <= last_frame + 1:
            raise ValueError(f"{record['path']} has an invalid number of 20 Hz frames")

        if not records:
            output.mkdir(parents=True, exist_ok=False)
        states, targets, points, metrics = tracker.rollout(reference)
        measured, error = None, None
        if metrics["completed"]:
            positions = aligned_human_positions(
                torch.tensor(points, dtype=torch.float32), REFERENCE_FPS, scale, frames
            )
            with torch.inference_mode():
                measured = task.measure_positions(positions[None]).reshape(-1).numpy()
            spans = np.diff(task.bounds, axis=-1).ravel()
            error = np.abs(measured - command) / spans
        if config.save_rollouts:
            write_rollout(output / f"{index:05d}.npz", states, targets, scale)
        records.append(
            dict(
                path=str(record["path"]),
                task=task.name,
                command=command.tolist(),
                measured=None if measured is None else measured.tolist(),
                normalized_error=None if error is None else error.tolist(),
                success_05=bool(error is not None and (error <= 0.05).all()),
                success_10=bool(error is not None and (error <= 0.10).all()),
                **metrics,
            )
        )
    if not records:
        raise ValueError("The evaluation index is empty")

    groups = {name: [] for name in dict.fromkeys(record["task"] for record in records)}
    for record in records:
        groups[record["task"]].append(record)
    per_task = {}
    all_components = []
    component_success = {0.05: [], 0.10: []}
    for task, selected in groups.items():
        errors = [
            record["normalized_error"] for record in selected if record["completed"]
        ]
        error_matrix = np.asarray(errors).reshape(-1, get_task(task).dimensions)
        components = error_matrix.mean(axis=0).tolist() if errors else None
        if components is not None:
            all_components.extend(components)
        rates = {
            threshold: (error_matrix <= threshold).sum(axis=0) / len(selected)
            for threshold in component_success
        }
        for threshold, values in rates.items():
            component_success[threshold].extend(values.tolist())
        per_task[task] = dict(
            clips=len(selected),
            completion_rate=float(
                np.mean([record["completed"] for record in selected])
            ),
            strict_rate=float(np.mean([record["strict"] for record in selected])),
            success_05=float(np.mean([record["success_05"] for record in selected])),
            success_10=float(np.mean([record["success_10"] for record in selected])),
            nmae_per_parameter=components,
            success_05_per_parameter=rates[0.05].tolist(),
            success_10_per_parameter=rates[0.10].tolist(),
        )
    summary = dict(
        records=records,
        per_task=per_task,
        nmae=float(np.mean(all_components)) if all_components else None,
        success_05_parameter_mean=float(np.mean(component_success[0.05])),
        success_10_parameter_mean=float(np.mean(component_success[0.10])),
    )
    (output / "results.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return output
