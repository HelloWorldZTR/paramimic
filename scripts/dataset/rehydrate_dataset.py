"""Rebuild ParaMimic training clips from local AMASS recordings and annotations."""

from pathlib import Path
import sys

import hydra

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from paramimic.data.rehydrate import rehydrate


@hydra.main(
    version_base="1.3", config_path="../../config", config_name="rehydrate_dataset"
)
def main(config):
    count = rehydrate(
        config.annotations,
        config.amass,
        config.skeleton,
        config.prompts,
        config.output,
    )
    print(f"Rehydrated {count} training clips to {config.output}")


if __name__ == "__main__":
    main()
