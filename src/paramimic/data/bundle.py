"""Write motion clips and prompt templates in the common training bundle format."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from paramimic.geometry.skeleton import HUMAN_FPS


def write_bundle(output, templates_path, clips, *, bin_fill=None):
    """Save streamed clips by index and publish them in that order."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    episodes = {}
    with TemporaryDirectory(dir=output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        (bundle / "motions").mkdir(parents=True)
        shutil.copyfile(templates_path, bundle / "templates.npz")
        for clip_index, episode, motion, quantity in clips:
            motion_path = f"motions/{clip_index:05d}.npz"
            np.savez(bundle / motion_path, motion=motion, quantity=quantity)
            episodes[clip_index] = {
                "mirror": False,
                "source_dataset": "amass",
                **episode,
                "motion": motion_path,
                "split": "train",
            }
        manifest = {
            "representation": "features20",
            "fps": HUMAN_FPS,
            "episodes": [episodes[key] for key in sorted(episodes)],
        }
        if bin_fill is not None:
            manifest["bin_fill"] = bin_fill
        (bundle / "portable.json").write_text(json.dumps(manifest, indent=2) + "\n")
        bundle.rename(output)
    return len(episodes)
