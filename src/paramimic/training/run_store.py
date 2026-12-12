"""Commit training state, RNG streams, contract digest, and log boundaries."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch


def canonical_json(value):
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def seed_everything(seed):
    """Seed Python, NumPy and Torch (including CUDA) before model/data sampling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state():
    """Snapshot global CPU/CUDA RNG streams for exact resume."""
    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def restore_rng(state):
    """Restore a snapshot from ``rng_state`` without consuming random numbers."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])


class RunStore:
    """Each numbered snapshot commits exactly the log bytes written before it."""

    def __init__(self, directory, metrics):
        self.directory = directory
        self.metrics = metrics

    @classmethod
    @contextmanager
    def open(cls, directory, resume):
        """Allow one writer and resume only the latest committed step in this run."""
        if type(resume) is not bool:
            raise ValueError("resume must be true or false")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / ".writer").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            checkpoints = sorted(
                directory.glob("step_*.pt"), key=lambda path: int(path.stem[5:])
            )
            if resume and not checkpoints:
                raise FileNotFoundError("No committed checkpoint in this run")
            if checkpoints and not resume:
                raise FileExistsError(
                    "This run exists. Select resume=true or a fresh run name."
                )
            snapshot = (
                torch.load(checkpoints[-1], map_location="cpu", weights_only=False)
                if resume
                else None
            )
            with (directory / "train.jsonl").open("a+b") as metrics:
                yield cls(directory, metrics), snapshot

    def restore_log(self, boundary):
        """Discard uncommitted log bytes, including a partial write after interruption."""
        if self.metrics.seek(0, 2) < boundary:
            raise ValueError("Metric log is shorter than its committed checkpoint")
        self.metrics.truncate(boundary)
        self.metrics.seek(boundary)

    def log(self, entry):
        self.metrics.write((entry + "\n").encode())
        self.metrics.flush()

    def checkpoint(self, state):
        """Publish a snapshot atomically after recording the current metric-log cursor."""
        state["metric_bytes"] = self.metrics.tell()
        self.save(f"step_{state['step']:06d}.pt", state)

    def save(self, filename, state):
        """Publish a training snapshot or the best adapter in this run."""
        destination = self.directory / filename
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            torch.save(state, temporary)
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
