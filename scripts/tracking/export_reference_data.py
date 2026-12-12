"""Export a flat SuperMimic tracking reference archive (motions.npz + clips.json) from retargeted G1 clips."""

from pathlib import Path
import sys

import hydra
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.tracking.prepare import export_reference_data


@hydra.main(
    version_base="1.3", config_path="../../config/tracking", config_name="prepare"
)
def main(config):
    if int(config.threads) < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(int(config.threads))
    output = export_reference_data(config)
    print(f"Saved tracker training reference data to {output}")


if __name__ == "__main__":
    main()
