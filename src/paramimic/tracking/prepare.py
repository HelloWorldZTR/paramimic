"""Export a flat SuperMimic tracking reference archive (motions.npz + clips.json)."""

import json
from pathlib import Path

import numpy as np

from paramimic.data.io import read_index_jsonl
from paramimic.g1 import REFERENCE_FPS, load_reference
from paramimic.g1.geometry import G1Geometry, build_model
from paramimic.tasks import get_task


def export_reference_data(config) -> Path:
    """Build mjlab's flat FK archive and a task index from local retargeted clips."""
    model = build_model(config.robot.xml, config.robot.timestep)
    geometry = G1Geometry(model, require_root_first=True)
    chunks, tasks, ends = [], [], []
    for record in read_index_jsonl(config.index):
        task = get_task(record["task"])
        reference, _ = load_reference(record["path"])
        if len(reference.qpos) < 3:
            raise ValueError(
                f"Training reference {record['path']} needs at least 3 frames"
            )
        _, _, arrays = geometry.reference_kinematics(reference)
        chunks.append(arrays)
        tasks.append(task.name)
        ends.append(len(reference.qpos) + (ends[-1] if ends else 0))
    if not chunks:
        raise ValueError("The reference index is empty")

    output = Path(config.output).expanduser()
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / "motions.npz",
        fps=REFERENCE_FPS,
        **{
            name: np.concatenate([chunk[name] for chunk in chunks])
            for name in chunks[0]
        },
    )
    metadata = dict(
        ends=ends,
        tasks=tasks,
        joint_names=geometry.joint_names,
        body_names=geometry.body_names,
    )
    (output / "clips.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return output
