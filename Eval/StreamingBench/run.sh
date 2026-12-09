#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EVAL_ROOT="$(cd -- "${HERE}/.." && pwd)"
source "${EVAL_ROOT}/common/server.sh"

MODEL_PATH=""
VIDEO_ROOT=""
OUTPUT_ROOT="outputs"
SERVER_HOST="127.0.0.1"
SERVER_PORT=18080
GPU_ID="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
WORKERS=4
LIMIT=""
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-path) MODEL_PATH="$2"; shift 2 ;;
    --video-root) VIDEO_ROOT="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --server-host) SERVER_HOST="$2"; shift 2 ;;
    --server-port) SERVER_PORT="$2"; shift 2 ;;
    --gpu) GPU_ID="$2"; shift 2 ;;
    --python) PYTHON_BIN="$2"; shift 2 ;;
    --workers) WORKERS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "${MODEL_PATH}" && -f "${MODEL_PATH}/config.json" ]] || { echo "Invalid --model-path (missing config.json)" >&2; exit 2; }
[[ -n "${VIDEO_ROOT}" && -d "${VIDEO_ROOT}" ]] || { echo "Missing --video-root directory" >&2; exit 2; }

if [[ -z "${STREAMINGBENCH_FFMPEG:-}" && ( ! -x "${EVAL_ROOT}/env/ffmpeg612/bin/ffmpeg" || ! -x "${EVAL_ROOT}/env/ffmpeg243/bin/ffmpeg" ) ]]; then
  if command -v conda >/dev/null 2>&1; then
    bash "${EVAL_ROOT}/env/install_ffmpeg.sh"
  fi
fi

RUN_DIR="${OUTPUT_ROOT}/StreamingBench"
CACHE_DIR="${OUTPUT_ROOT}/cache/streaming"

if (( DRY_RUN )); then
  "${PYTHON_BIN}" -c "import sys; sys.path.insert(0, '${HERE}'); from frame_sampling import check_ffmpeg; print('StreamingBench tools:', check_ffmpeg())"
  printf 'StreamingBench: recent30 at 1 FPS, short448, greedy, videos=%s\n' "${VIDEO_ROOT}"
  exit 0
fi

mkdir -p "${RUN_DIR}" "${CACHE_DIR}"
ensure_local_server "${PYTHON_BIN}" "${MODEL_PATH}" "${SERVER_HOST}" "${SERVER_PORT}" "${GPU_ID}" "${OUTPUT_ROOT}" "${OUTPUT_ROOT}" "${RUN_DIR}/model_server.log"

ARGS=(--model-path "${MODEL_PATH}" --server-host "${SERVER_HOST}" --server-port "${SERVER_PORT}"
  --video-root "${VIDEO_ROOT}" --run-dir "${RUN_DIR}"
  --frame-cache-root "${CACHE_DIR}" --workers "${WORKERS}")
[[ -z "${LIMIT}" ]] || ARGS+=(--limit "${LIMIT}")
"${PYTHON_BIN}" "${HERE}/evaluate.py" "${ARGS[@]}"
stop_local_server
"${PYTHON_BIN}" "${HERE}/score.py" --model ours --run-dir "${RUN_DIR}"
