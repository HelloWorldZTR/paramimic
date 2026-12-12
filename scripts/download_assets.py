"""Download publicly available model and simulation assets for ParaMimic.

Public assets downloaded automatically:
- ``backbone``: Official FrankenMotion diffusion checkpoint (Hugging Face, SHA-256 verified).
- ``gmr_g1``: Unitree G1 mocap MJCF XML and meshes pinned to YanjieZe/GMR.
- ``tracker_g1``: Robot-only Unitree G1 MJCF XML with sole collision capsules pinned to mjlab 1.1.1.

License-gated assets (AMASS recordings and the SMPL-H body model) require
external registration and cannot be downloaded anonymously. Once you obtain
``SMPLH_NEUTRAL.npz`` (or ``smplh/*/model.npz``), pass ``--smplh`` to build
``skeleton.npz`` locally.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "assets"
DEFAULT_ANNOTATIONS = REPO_ROOT / "data" / "annotations" / "real_cleaned.jsonl"

BACKBONE_REPO = "Coral79/frankenmotion"
BACKBONE_REVISION = "a008b72ca4780cd19cba8b62b8772004f4750655"
BACKBONE_FILENAME = "frankenmotion.ckpt"
BACKBONE_SHA256 = (
    "c9dca1988dd08dd9e2164ac4cf6ae8fece23011a6371e83d502cdfabe5352e18"
)

GMR_COMMIT = "25f56db79ac411258b377b6d4ccba0c8ff3372ac"
GMR_ARCHIVE_URL = f"https://github.com/YanjieZe/GMR/archive/{GMR_COMMIT}.tar.gz"
GMR_SUBPATH = "assets/unitree_g1"

MJLAB_TAG = "v1.1.1"
MJLAB_ARCHIVE_URL = (
    f"https://github.com/mujocolab/mjlab/archive/refs/tags/{MJLAB_TAG}.tar.gz"
)
MJLAB_SUBPATH = "src/mjlab/asset_zoo/robots/unitree_g1/xmls"

# Reference skeleton height (m) matching the ParaMimic training corpus.
DEFAULT_REFERENCE_HEIGHT = 1.3725929260253906

PUBLIC_ASSETS = ("backbone", "gmr_g1", "tracker_g1")
ALL_ASSET_CHOICES = (*PUBLIC_ASSETS, "skeleton")
CHUNK_SIZE = 1024 * 1024


def compute_sha256(file_path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as stream:
        while True:
            chunk = stream.read(CHUNK_SIZE)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def download_file(
    url: str,
    destination: Path,
    expected_sha256: str | None = None,
    force: bool = False,
) -> Path:
    """Download a single URL atomically and optionally verify its SHA-256."""
    destination = destination.resolve()
    if destination.exists() and not force:
        if expected_sha256 is None or compute_sha256(destination) == expected_sha256:
            print(f"[skip] {destination} already present and verified")
            return destination
        print(f"[warn] SHA-256 mismatch on existing {destination}; re-downloading")

    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {url}")
    request = urllib.request.Request(
        url, headers={"User-Agent": "ParaMimic-Asset-Downloader/1.0"}
    )
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".download_", delete=False
    ) as temporary_stream:
        temporary_path = Path(temporary_stream.name)
        try:
            with urllib.request.urlopen(request) as response:
                total_header = response.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header else None
                downloaded_bytes = 0
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    temporary_stream.write(chunk)
                    downloaded_bytes += len(chunk)
                    if total_bytes:
                        percent = 100.0 * downloaded_bytes / total_bytes
                        downloaded_mb = downloaded_bytes / (1024 * 1024)
                        total_mb = total_bytes / (1024 * 1024)
                        sys.stdout.write(
                            f"\r  {downloaded_mb:6.1f} / {total_mb:6.1f} MiB ({percent:5.1f}%)"
                        )
                        sys.stdout.flush()
            if total_bytes:
                sys.stdout.write("\n")
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    try:
        if expected_sha256 is not None:
            actual_sha256 = compute_sha256(temporary_path)
            if actual_sha256 != expected_sha256:
                raise ValueError(
                    f"SHA-256 mismatch for {url}: "
                    f"expected {expected_sha256}, got {actual_sha256}"
                )
        temporary_path.replace(destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    print(f"[ok] Saved {destination}")
    return destination


def extract_archive_subdir(
    archive_path: Path,
    subpath: str,
    destination: Path,
    force: bool = False,
) -> Path:
    """Extract only ``subpath`` from a GitHub-style tarball into ``destination``."""
    destination = destination.resolve()
    normalized_subpath = subpath.strip("/")
    staging_root = Path(
        tempfile.mkdtemp(prefix=".extract_", dir=destination.parent)
    )
    extracted_files = 0
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            for member in archive.getmembers():
                if not member.isfile():
                    continue
                parts = Path(member.name).parts
                if len(parts) < 2:
                    continue
                # Strip the top-level repository-commit directory created by GitHub archives.
                inner_path = Path(*parts[1:])
                inner_posix = inner_path.as_posix()
                prefix = f"{normalized_subpath}/"
                if not inner_posix.startswith(prefix):
                    continue
                relative_path = Path(inner_posix[len(prefix) :])
                if relative_path.is_absolute() or ".." in relative_path.parts:
                    raise ValueError(f"Unsafe archive member path: {member.name}")
                target_file = staging_root / relative_path
                target_file.parent.mkdir(parents=True, exist_ok=True)
                source_stream = archive.extractfile(member)
                if source_stream is None:
                    continue
                with source_stream, target_file.open("wb") as output_stream:
                    shutil.copyfileobj(source_stream, output_stream)
                extracted_files += 1

        if extracted_files == 0:
            raise RuntimeError(
                f"Subpath '{normalized_subpath}' not found in archive {archive_path}"
            )
        if destination.exists():
            if not force:
                shutil.rmtree(staging_root)
                return destination
            shutil.rmtree(destination)
        staging_root.replace(destination)
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise

    print(f"[ok] Extracted {extracted_files} files into {destination}")
    return destination


def download_backbone(output_root: Path, force: bool = False) -> Path:
    """Download and verify the official FrankenMotion diffusion checkpoint."""
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = (
        f"{endpoint}/{BACKBONE_REPO}/resolve/"
        f"{BACKBONE_REVISION}/{BACKBONE_FILENAME}"
    )
    destination = output_root / "frankenmotion" / BACKBONE_FILENAME
    return download_file(
        url, destination, expected_sha256=BACKBONE_SHA256, force=force
    )


def download_github_subdir(
    archive_url: str,
    subpath: str,
    destination: Path,
    marker_relative_path: str,
    force: bool = False,
) -> Path:
    """Download a pinned GitHub tarball and extract one asset directory."""
    marker_file = destination / marker_relative_path
    if marker_file.exists() and not force:
        print(f"[skip] {marker_file} already present")
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=destination.parent, prefix=".tarball_"
    ) as temporary_dir:
        tarball_path = Path(temporary_dir) / "archive.tar.gz"
        download_file(archive_url, tarball_path, force=True)
        return extract_archive_subdir(
            tarball_path, subpath, destination, force=force
        )


def build_skeleton_from_smplh(
    smplh_path: Path,
    destination: Path,
    reference_height: float = DEFAULT_REFERENCE_HEIGHT,
    force: bool = False,
) -> Path:
    """Extract ParaMimic's ``skeleton.npz`` (J, parents, height) from SMPL-H."""
    import numpy as np

    destination = destination.resolve()
    if destination.exists() and not force:
        print(f"[skip] {destination} already present")
        return destination

    smplh_path = Path(smplh_path).expanduser().resolve()
    if not smplh_path.exists():
        raise FileNotFoundError(f"SMPL-H body model not found: {smplh_path}")

    with np.load(smplh_path, allow_pickle=True) as archive:
        regressor = archive["J_regressor"]
        if regressor.ndim == 0:
            # Handle pickled sparse regressors occasionally stored in SMPL-H archives.
            regressor = regressor.item()
        template = np.asarray(archive["v_template"], dtype=np.float32)
        joints = np.asarray(regressor.dot(template), dtype=np.float32)
        parents = np.asarray(archive["kintree_table"][0], dtype=np.int64).copy()

    parents[0] = -1
    if joints.shape != (52, 3) or parents.shape != (52,):
        raise ValueError(
            f"Expected a 52-joint SMPL-H model, got J={joints.shape}, parents={parents.shape}"
        )
    if not np.isfinite(joints).all() or not 0.0 < reference_height < 3.0:
        raise ValueError("Invalid SMPL-H rest joints or reference height")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".skeleton_", suffix=".npz", delete=False
    ) as temporary_stream:
        temporary_path = Path(temporary_stream.name)
    try:
        np.savez(
            temporary_path,
            J=joints,
            parents=parents,
            height=np.float64(reference_height),
        )
        temporary_path.replace(destination)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    print(
        f"[ok] Built {destination} from {smplh_path} "
        f"(sha256={compute_sha256(destination)})"
    )
    return destination


def required_amass_subsets(annotations_path: Path = DEFAULT_ANNOTATIONS) -> list[str]:
    """Read the sorted AMASS sub-dataset names referenced by ``real_cleaned.jsonl``."""
    if not annotations_path.exists():
        return []
    subsets: set[str] = set()
    with annotations_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            subsets.add(record["source"].split("/", 1)[0])
    return sorted(subsets)


def write_env_file(output_root: Path, repo_root: Path = REPO_ROOT) -> Path:
    """Write ``<output_root>/env.sh`` with standard ParaMimic asset paths."""
    output_root = output_root.resolve()
    env_path = output_root / "env.sh"
    lines = [
        "# Generated by scripts/download_assets.py",
        "# Usage: source assets/env.sh",
        f'export BACKBONE_CHECKPOINT="{output_root / "frankenmotion" / BACKBONE_FILENAME}"',
        f'export SKELETON_ASSET="{output_root / "skeleton.npz"}"',
        f'export PORTABLE_DATASET="{repo_root / "datasets" / "real_cleaned"}"',
        f'export GMR_ROBOT_XML="{output_root / "unitree_g1_gmr" / "g1_mocap_29dof.xml"}"',
        f'export TRACKER_ROBOT_XML="{output_root / "unitree_g1_tracker" / "g1.xml"}"',
        "",
    ]
    env_path.parent.mkdir(parents=True, exist_ok=True)
    env_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ok] Wrote environment file {env_path}")
    return env_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ParaMimic public model and simulation assets."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination directory for downloaded assets (default: ./assets).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=ALL_ASSET_CHOICES,
        default=None,
        help=(
            "Process only the selected asset groups "
            "(backbone, gmr_g1, tracker_g1, skeleton)."
        ),
    )
    parser.add_argument(
        "--smplh",
        type=Path,
        default=None,
        help="Local SMPL-H .npz body model to convert into <output>/skeleton.npz.",
    )
    parser.add_argument(
        "--reference-height",
        type=float,
        default=DEFAULT_REFERENCE_HEIGHT,
        help="Reference height stored in skeleton.npz (default: ParaMimic corpus calibration).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download or rebuild assets even if target files already exist.",
    )
    parser.add_argument(
        "--no-write-env",
        action="store_true",
        help="Do not write <output>/env.sh.",
    )
    parser.add_argument(
        "--list-amass",
        action="store_true",
        help="Print the AMASS sub-datasets required by data/annotations/real_cleaned.jsonl and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.list_amass:
        subsets = required_amass_subsets()
        print(f"Required AMASS sub-datasets ({len(subsets)}):")
        for subset_name in subsets:
            print(f"  - {subset_name}")
        return

    output_root = args.output.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    selected = tuple(args.only) if args.only is not None else PUBLIC_ASSETS

    if "backbone" in selected:
        download_backbone(output_root, force=args.force)

    if "gmr_g1" in selected:
        download_github_subdir(
            GMR_ARCHIVE_URL,
            GMR_SUBPATH,
            output_root / "unitree_g1_gmr",
            marker_relative_path="g1_mocap_29dof.xml",
            force=args.force,
        )

    if "tracker_g1" in selected:
        download_github_subdir(
            MJLAB_ARCHIVE_URL,
            MJLAB_SUBPATH,
            output_root / "unitree_g1_tracker",
            marker_relative_path="g1.xml",
            force=args.force,
        )

    should_build_skeleton = args.smplh is not None or "skeleton" in selected
    if should_build_skeleton:
        if args.smplh is None:
            raise ValueError("--only skeleton requires --smplh /path/to/model.npz")
        build_skeleton_from_smplh(
            args.smplh,
            output_root / "skeleton.npz",
            reference_height=args.reference_height,
            force=args.force,
        )

    if not args.no_write_env:
        write_env_file(output_root)

    skeleton_path = output_root / "skeleton.npz"
    print("\n--- Summary ---")
    print(f"Assets directory: {output_root}")
    if not args.no_write_env:
        print(f"Load paths with:  source {output_root / 'env.sh'}")
    if not skeleton_path.exists():
        print(
            "\n[manual step] SMPL-H skeleton is license-gated and not downloaded automatically.\n"
            "  1. Register and download SMPL-H (SMPLH_NEUTRAL.npz or AMASS smplh/*/model.npz)\n"
            "     from https://mano.is.tue.mpg.de/ or https://amass.is.tue.mpg.de/ .\n"
            "  2. Extract skeleton.npz with:\n"
            f"     python scripts/download_assets.py --only skeleton --output {output_root} --smplh /path/to/model.npz"
        )
    subsets = required_amass_subsets()
    if subsets:
        print(
            "\n[manual step] AMASS recordings are license-gated (https://amass.is.tue.mpg.de/).\n"
            f"  Download these {len(subsets)} SMPL+H G sub-datasets under a common AMASS root:\n"
            "  " + ", ".join(subsets)
        )


if __name__ == "__main__":
    main()
