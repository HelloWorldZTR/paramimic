#!/usr/bin/env bash
# Prepare references (optional), train, and export the SuperMimic Unitree G1 tracker.
#
# Usage:
#   TRAIN_INDEX=datasets/tracking/train.jsonl bash scripts/train_tracker.sh
#   REFERENCES_DIR=datasets/tracking/train bash scripts/train_tracker.sh stop_after=null
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/assets/env.sh}"

# shellcheck source=scripts/_env.sh
source "${REPO_ROOT}/scripts/_env.sh"
load_env_defaults "${ENV_FILE}"

if [[ -z "${TRACKER_ROBOT_XML:-}" || ! -f "${TRACKER_ROBOT_XML}" ]]; then
    echo "Error: TRACKER_ROBOT_XML not found (${TRACKER_ROBOT_XML:-unset}). Run python scripts/download_assets.py first." >&2
    exit 1
fi

TRAIN_INDEX="${TRAIN_INDEX:-}"
REFERENCES_DIR="${REFERENCES_DIR:-datasets/tracking/train}"
TRAIN_OUTPUT="${TRAIN_OUTPUT:-outputs/tracking/train}"
ACTOR_OUTPUT="${ACTOR_OUTPUT:-outputs/tracking/actor}"
EXPORT_ACTOR="${EXPORT_ACTOR:-1}"

cd "${REPO_ROOT}"

if [[ -n "${TRAIN_INDEX}" ]]; then
    echo "==> Preparing cached FK tracker references from ${TRAIN_INDEX} into ${REFERENCES_DIR}"
    "${PYTHON_BIN}" scripts/tracking/export_reference_data.py \
        "index=${TRAIN_INDEX}" \
        "output=${REFERENCES_DIR}"
fi

echo "==> Training SuperMimic G1 tracker into ${TRAIN_OUTPUT}"
"${PYTHON_BIN}" scripts/tracking/supermimic.py --config-name train \
    "references=${REFERENCES_DIR}" \
    "output=${TRAIN_OUTPUT}" \
    "$@"

if [[ "${EXPORT_ACTOR}" == "1" ]]; then
    echo "==> Exporting standalone TorchScript actor into ${ACTOR_OUTPUT}"
    "${PYTHON_BIN}" scripts/tracking/supermimic.py --config-name export \
        "checkpoint=${TRAIN_OUTPUT}/final.pt" \
        "output=${ACTOR_OUTPUT}"
fi
