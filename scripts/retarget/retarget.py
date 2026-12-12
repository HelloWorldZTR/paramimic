"""Retarget a 20 Hz motion clip with Hydra-selected grounding and PA objectives."""

from pathlib import Path
import sys

import hydra
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.retarget.pipeline import run


@hydra.main(version_base="1.3", config_path="../../config/retarget", config_name="g1")
def main(config):
    if int(config.threads) < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(int(config.threads))
    output = run(config)
    print(f"Saved G1 reference to {output}")


if __name__ == "__main__":
    main()
