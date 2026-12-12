"""Load 20 Hz motion crops and prompt tensors from local training bundles."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from paramimic.tasks import get_task

from .io import file_sha256
from .text import read_task_templates, text_batch


def read_motion(path):
    with np.load(path, allow_pickle=False) as archive:
        return {
            key: torch.from_numpy(archive[key].copy()).float()
            for key in ("motion", "quantity")
        }


class PortableDataset:
    """Load training clips in bundle order within each task and build padded batches."""

    def __init__(self, roots, tasks):
        self.groups = {}
        self.rows = []
        self.items = []
        self.templates = {}
        self.bundle_hashes = []
        identities = set()
        for location in roots:
            root = Path(location)
            index_path = root / "portable.json"
            index = json.loads(index_path.read_text())
            self.bundle_hashes.append(file_sha256(index_path))
            self.load_rehydrated(root, index, tasks, identities)
        if any(get_task(name).index not in self.groups for name in tasks):
            raise ValueError("Missing requested training task")

    def add_clip(self, task, identity, source, item):
        self.groups.setdefault(task.index, []).append(len(self.rows))
        self.rows.append(
            {
                "id": identity,
                "task": task.name,
                "source_dataset": source,
                "split": "train",
                "source_split": "train",
            }
        )
        self.items.append(item)

    def load_rehydrated(self, root, index, tasks, identities):
        """Load the clip list and prompt tensors from a local portable bundle."""
        with np.load(root / "templates.npz", allow_pickle=False) as templates:
            for name in tasks:
                episodes = [row for row in index["episodes"] if row["task"] == name]
                if not episodes:
                    continue
                task = get_task(name)
                self.templates[name] = read_task_templates(templates, name)
                for episode in episodes:
                    identity = (
                        name,
                        episode["source"],
                        episode["start_frame"],
                        episode["stop_frame"],
                        episode["mirror"],
                    )
                    if identity in identities:
                        raise ValueError(f"Duplicate portable clip: {identity}")
                    identities.add(identity)
                    item = read_motion(root / episode["motion"])
                    self.add_clip(
                        task,
                        ":".join(map(str, identity)),
                        episode["source_dataset"],
                        item,
                    )

    def batch(self, indices, device, prompt_indices=None):
        """Build a padded supervised motion batch on ``device``."""
        items = [self.items[index] for index in indices]
        names = [self.rows[index]["task"] for index in indices]
        lengths = torch.tensor(
            [len(item["motion"]) for item in items],
            device=device,
        )
        frames = int(lengths.max())
        if prompt_indices is None:
            prompt_indices = torch.randint(3, (len(items),)).tolist()
        result = text_batch(names, self.templates, lengths, prompt_indices, device)
        result["source"] = [self.rows[index]["source_dataset"] for index in indices]
        result["motion"] = torch.stack(
            [
                functional.pad(item["motion"], (0, 0, 0, frames - len(item["motion"])))
                for item in items
            ]
        ).to(device)
        # Scalars, turn angle/radius, and reach XYZ share three padded slots.
        result["quantity"] = torch.stack(
            [
                functional.pad(
                    item["quantity"].reshape(-1), (0, 3 - item["quantity"].numel())
                )
                for item in items
            ]
        ).to(device)
        return result
