#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EVAL_ROOT="$(cd -- "${HERE}/.." && pwd)"
source "${EVAL_ROOT}/common/server.sh"

MODEL_PATH=""
IMAGE_ROOT=""
OUTPUT_ROOT="outputs"
SERVER_HOST="127.0.0.1"
SERVER_PORT=18080
GPU_ID="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
LIMIT=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --image-root) IMAGE_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --server-host) SERVER_HOST="$2"; shift 2 ;;
    --server-port) SERVER_PORT="$2"; shift 2 ;;
    --gpu) GPU_ID="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "${MODEL_PATH}" && -f "${MODEL_PATH}/config.json" ]] || { echo "Invalid --model-path (missing config.json)" >&2; exit 2; }
[[ -n "${IMAGE_ROOT}" && -d "${IMAGE_ROOT}" ]] || { echo "Missing --image-root directory" >&2; exit 2; }

RUN_DIR="${OUTPUT_ROOT}/IPIBench"

if (( DRY_RUN )); then
  printf 'IPIBench: fps=1, history_frames=30, images=%s\n' "${IMAGE_ROOT}"
  exit 0
fi

mkdir -p "${RUN_DIR}"
ensure_local_server "${PYTHON_BIN}" "${MODEL_PATH}" "${SERVER_HOST}" "${SERVER_PORT}" "${GPU_ID}" "${IMAGE_ROOT}" "${OUTPUT_ROOT}" "${RUN_DIR}/model_server.log"

ARGS=(--model ours --model-path "${MODEL_PATH}" --server-host "${SERVER_HOST}" --server-port "${SERVER_PORT}"
  --image-root "${IMAGE_ROOT}" --run-dir "${RUN_DIR}")
[[ -z "${LIMIT}" ]] || ARGS+=(--limit-samples "${LIMIT}")
"${PYTHON_BIN}" "${HERE}/evaluate.py" "${ARGS[@]}"
stop_local_server

if [[ -z "${LIMIT}" ]]; then
  "${PYTHON_BIN}" "${HERE}/score.py" --python-bin "${PYTHON_BIN}" --run-dir "${RUN_DIR}"
fi
