"""Launch supervised human motion adapter training using the selected Hydra configuration."""

from pathlib import Path
import sys

import hydra

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.training.runner import run


@hydra.main(version_base="1.3", config_path="../../config", config_name="train")
def main(config):
    run(config)


if __name__ == "__main__":
    main()
