"""Generate a 20 Hz human motion clip from a trained ParaMimic adapter."""

from pathlib import Path
import sys

import hydra
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.inference import generate_motion


@hydra.main(version_base="1.3", config_path="../../config", config_name="infer")
def main(config):
    if config.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(config.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    output_path, measured = generate_motion(config, Path(config.prompts))
    print(
        f"Saved 20 Hz motion clip to {output_path} "
        f"(task={config.task}, measured={measured.tolist()})"
    )


if __name__ == "__main__":
    main()
