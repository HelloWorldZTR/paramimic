"""File hashing, JSONL loading, safe path resolution, and atomic NPZ writes."""

import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np


def read_jsonl(path):
    """Parse non-empty lines of a JSONL file."""
    return [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]


def read_index_jsonl(path):
    """Yield JSONL index rows with each ``path`` resolved relative to the index file."""
    index = Path(path).expanduser().resolve()
    for record in read_jsonl(index):
        record["path"] = index.parent / Path(record["path"]).expanduser()
        yield record


def relative_source(root, relative):
    """Resolve a user-supplied relative path and reject escapes above ``root``."""
    root = Path(root).resolve()
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Source path must be relative: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Source escapes configured root: {relative}")
    return resolved


def file_sha256(path):
    """Hash a file in bounded-memory chunks for asset/checkpoint identity."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_npz(path, *, compressed=True, **arrays) -> Path:
    """Write an NPZ archive via a same-directory temporary file and atomic replace."""
    output_path = Path(path).expanduser()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=output_path.parent, prefix=".tmp_", suffix=".npz", delete=False
    ) as stream:
        temporary_path = Path(stream.name)
    try:
        saver = np.savez_compressed if compressed else np.savez
        saver(temporary_path, **arrays)
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise
    return output_path
