"""Evaluate a trained human motion adapter on the frozen command benchmark."""

from pathlib import Path
import sys

import hydra
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.benchmark import run_benchmark
from paramimic.data.text import read_task_templates
from paramimic.geometry.skeleton import Skeleton
from paramimic.inference import load_model
from paramimic.tasks import TASK_NAMES


@hydra.main(
    version_base="1.3", config_path="../../config", config_name="benchmark_motion"
)
def main(config):
    torch.set_num_threads(config.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    tasks = config.tasks or TASK_NAMES
    with np.load(config.prompts, allow_pickle=False) as archive:
        templates = {name: read_task_templates(archive, name) for name in tasks}
    model = load_model(config)
    skeleton = Skeleton(config.skeleton).to(config.device)
    run_benchmark(model, skeleton, templates, tasks, config.benchmark, config.output)


if __name__ == "__main__":
    main()
