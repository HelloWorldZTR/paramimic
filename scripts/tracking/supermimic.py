"""Train, export, track or evaluate the SuperMimic-based G1 tracker."""

from importlib import import_module
from pathlib import Path
import sys

import hydra
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

ENTRY_POINTS = {
    "train": "training",
    "export": "export",
    "track": "inference",
    "evaluate": "evaluation",
}


@hydra.main(
    version_base="1.3", config_path="../../config/tracking", config_name="track"
)
def main(config):
    if int(config.threads) < 1:
        raise ValueError("threads must be positive")
    if config.stage not in ENTRY_POINTS:
        raise ValueError(
            f"Unknown tracker stage '{config.stage}'; expected one of {tuple(ENTRY_POINTS)}"
        )
    torch.set_num_threads(int(config.threads))
    module = import_module(f"paramimic.tracking.{ENTRY_POINTS[config.stage]}")
    output = getattr(module, config.stage)(config)
    print(f"Saved tracker output to {output}")


if __name__ == "__main__":
    main()
