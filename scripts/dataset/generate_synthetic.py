"""Generate a local training bundle using the frozen FrankenMotion backbone."""

from pathlib import Path
import sys

import hydra
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.synthesize.generation import generate_synthetic


@hydra.main(
    version_base="1.3", config_path="../../config", config_name="generate_synthetic"
)
def main(config):
    if config.threads < 1:
        raise ValueError("threads must be positive")
    torch.set_num_threads(config.threads)
    torch.backends.mha.set_fastpath_enabled(False)
    count = generate_synthetic(config, config.prompts)
    print(f"Generated {count} synthetic training clips in {config.output}")


if __name__ == "__main__":
    main()
