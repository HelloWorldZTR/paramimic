#!/usr/bin/env bash
# End-to-end single-clip inference: generate human motion -> retarget to G1 -> track in MuJoCo.
#
# Usage:
#   MOTION_CHECKPOINT=outputs/temporal_film/step_070000.pt \
#   bash scripts/run_inference.sh reach "[0.2,-0.22,0.18]" 60
#
# Optional environment variables:
#   MOTION_MODEL=temporal_film            (temporal_film|adaln|cross_attention|mlp)
#   MOTION_SEED=0
#   MOTION_DEVICE=cuda
#   TRACKER_ACTOR=outputs/tracking/actor/policy.pt   (if set, runs MuJoCo tracking)
#   OUTPUT_DIR=outputs/pipeline/reach
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
ENV_FILE="${ENV_FILE:-${REPO_ROOT}/assets/env.sh}"

# shellcheck source=scripts/_env.sh
source "${REPO_ROOT}/scripts/_env.sh"
load_env_defaults "${ENV_FILE}"

if [[ $# -lt 2 ]]; then
    echo "Usage: MOTION_CHECKPOINT=/path/to/step.pt bash scripts/run_inference.sh <task> <command> [frames]" >&2
    echo "Example: MOTION_CHECKPOINT=outputs/temporal_film/step_070000.pt bash scripts/run_inference.sh reach '[0.2,-0.22,0.18]' 60" >&2
    exit 1
fi

TASK_NAME="$1"
COMMAND_VALUE="$2"
FRAMES="${3:-60}"

MOTION_CHECKPOINT="${MOTION_CHECKPOINT:-}"
MOTION_MODEL="${MOTION_MODEL:-temporal_film}"
MOTION_SEED="${MOTION_SEED:-0}"
MOTION_DEVICE="${MOTION_DEVICE:-cuda}"
TRACKER_ACTOR="${TRACKER_ACTOR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/pipeline/${TASK_NAME}}"

if [[ -z "${MOTION_CHECKPOINT}" || ! -f "${MOTION_CHECKPOINT}" ]]; then
    echo "Error: set MOTION_CHECKPOINT=/path/to/step_XXXXXX.pt before running scripts/run_inference.sh" >&2
    exit 1
fi

# Format scalar commands as single-element lists for retarget.py, which expects a list.
if [[ "${COMMAND_VALUE}" == \[*\] ]]; then
    COMMAND_LIST="${COMMAND_VALUE}"
else
    COMMAND_LIST="[${COMMAND_VALUE}]"
fi

HUMAN_NPZ="${OUTPUT_DIR}/human_20hz.npz"
G1_NPZ="${OUTPUT_DIR}/g1_50hz.npz"
TRACK_DIR="${OUTPUT_DIR}/rollout"

cd "${REPO_ROOT}"

echo "==> [1/3] Generating 20 Hz human motion (${TASK_NAME}, command=${COMMAND_LIST}, frames=${FRAMES})"
"${PYTHON_BIN}" scripts/paramimic/infer_motion.py \
    "model=${MOTION_MODEL}" \
    "checkpoint=${MOTION_CHECKPOINT}" \
    "task=${TASK_NAME}" \
    "command=${COMMAND_LIST}" \
    "frames=${FRAMES}" \
    "seed=${MOTION_SEED}" \
    "device=${MOTION_DEVICE}" \
    "output=${HUMAN_NPZ}"

echo "==> [2/3] Retargeting to 50 Hz Unitree G1 (${G1_NPZ})"
"${PYTHON_BIN}" scripts/retarget/retarget.py \
    "motion=${HUMAN_NPZ}" \
    "task=${TASK_NAME}" \
    "command=${COMMAND_LIST}" \
    "output=${G1_NPZ}"

if [[ -n "${TRACKER_ACTOR}" ]]; then
    echo "==> [3/3] Tracking in MuJoCo with ${TRACKER_ACTOR}"
    "${PYTHON_BIN}" scripts/tracking/supermimic.py \
        "actor=${TRACKER_ACTOR}" \
        "reference=${G1_NPZ}" \
        "output=${TRACK_DIR}"
else
    echo "==> [3/3] Skipped MuJoCo tracking (set TRACKER_ACTOR=outputs/tracking/actor/policy.pt to enable)"
fi
