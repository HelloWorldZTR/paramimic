#!/usr/bin/env bash
# Launch supervised training for a ParaMimic human motion adapter.
#
# Usage:
#   bash scripts/train_motion.sh [temporal_film|adaln|cross_attention|mlp] [Hydra overrides...]
#   USE_SYNTHETIC=0 bash scripts/train_motion.sh temporal_film run_name=temporal_film_real
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/assets/env.sh}"

# shellcheck source=scripts/_env.sh
source "${REPO_ROOT}/scripts/_env.sh"
load_env_defaults "${ENV_FILE}"

EXPERIMENT="${1:-temporal_film}"
if [[ $# -gt 0 ]]; then
    shift
fi

case "${EXPERIMENT}" in
    temporal_film|adaln|cross_attention|mlp) ;;
    *)
        echo "Error: unknown experiment '${EXPERIMENT}'. Choose one of: temporal_film, adaln, cross_attention, mlp." >&2
        exit 1
        ;;
esac

if [[ -z "${BACKBONE_CHECKPOINT:-}" || ! -f "${BACKBONE_CHECKPOINT}" ]]; then
    echo "Error: BACKBONE_CHECKPOINT not found (${BACKBONE_CHECKPOINT:-unset}). Run python scripts/download_assets.py first." >&2
    exit 1
fi
if [[ -z "${SKELETON_ASSET:-}" || ! -f "${SKELETON_ASSET}" ]]; then
    echo "Error: SKELETON_ASSET not found (${SKELETON_ASSET:-unset}). Build it with scripts/download_assets.py --only skeleton --smplh /path/to/model.npz." >&2
    exit 1
fi

export PORTABLE_DATASET="${PORTABLE_DATASET:-${REPO_ROOT}/datasets/real_cleaned}"
export SYNTHETIC_DATASET="${SYNTHETIC_DATASET:-${REPO_ROOT}/datasets/synthetic}"

EXTRA_ARGS=()
case "${USE_SYNTHETIC:-}" in
    0) EXTRA_ARGS+=("data.roots=[${PORTABLE_DATASET}]") ;;
    1) EXTRA_ARGS+=("data.roots=[${PORTABLE_DATASET},${SYNTHETIC_DATASET}]") ;;
esac

cd "${REPO_ROOT}"
exec "${PYTHON_BIN}" scripts/paramimic/train_motion.py \
    "experiment=${EXPERIMENT}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "$@"
