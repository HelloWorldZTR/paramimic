#!/usr/bin/env bash
# Rehydrate real AMASS clips and optionally generate synthetic bin-filling clips.
#
# Usage:
#   AMASS_ROOT=/path/to/AMASS bash scripts/prepare_data.sh
#   AMASS_ROOT=/path/to/AMASS GENERATE_SYNTHETIC=1 bash scripts/prepare_data.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/assets/env.sh}"

# shellcheck source=scripts/_env.sh
source "${REPO_ROOT}/scripts/_env.sh"
load_env_defaults "${ENV_FILE}"

AMASS_ROOT="${AMASS_ROOT:-}"
REAL_OUTPUT="${REAL_OUTPUT:-datasets/real_cleaned}"
SYNTHETIC_OUTPUT="${SYNTHETIC_OUTPUT:-datasets/synthetic}"
GENERATE_SYNTHETIC="${GENERATE_SYNTHETIC:-0}"

if [[ -z "${AMASS_ROOT}" ]]; then
    echo "Error: set AMASS_ROOT=/path/to/AMASS before running scripts/prepare_data.sh" >&2
    exit 1
fi
if [[ -z "${SKELETON_ASSET:-}" || ! -f "${SKELETON_ASSET}" ]]; then
    echo "Error: SKELETON_ASSET is missing (${SKELETON_ASSET:-unset}). Run scripts/download_assets.py --only skeleton --smplh /path/to/model.npz first." >&2
    exit 1
fi

cd "${REPO_ROOT}"

echo "==> Rehydrating real AMASS clips into ${REAL_OUTPUT}"
"${PYTHON_BIN}" scripts/dataset/rehydrate_dataset.py \
    "amass=${AMASS_ROOT}" \
    "skeleton=${SKELETON_ASSET}" \
    "output=${REAL_OUTPUT}"

if [[ "${GENERATE_SYNTHETIC}" == "1" ]]; then
    if [[ -z "${BACKBONE_CHECKPOINT:-}" || ! -f "${BACKBONE_CHECKPOINT}" ]]; then
        echo "Error: BACKBONE_CHECKPOINT is missing (${BACKBONE_CHECKPOINT:-unset}). Run scripts/download_assets.py first." >&2
        exit 1
    fi
    echo "==> Generating synthetic training clips into ${SYNTHETIC_OUTPUT}"
    "${PYTHON_BIN}" scripts/dataset/generate_synthetic.py \
        "train_dataset=${REAL_OUTPUT}" \
        "output=${SYNTHETIC_OUTPUT}" \
        "$@"
fi
