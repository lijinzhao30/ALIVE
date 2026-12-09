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
JUDGE_MODEL=""
API_BASE=""
API_KEY=""
API_VERSION=""
JUDGE_WORKERS=24
INFERENCE_ONLY=0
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
    --judge-model) JUDGE_MODEL="$2"; shift 2 ;;
    --api-base) API_BASE="$2"; shift 2 ;;
    --api-key) API_KEY="$2"; shift 2 ;;
    --api-version) API_VERSION="$2"; shift 2 ;;
    --judge-workers) JUDGE_WORKERS="$2"; shift 2 ;;
    --inference-only) INFERENCE_ONLY=1; shift ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

[[ -n "${MODEL_PATH}" && -f "${MODEL_PATH}/config.json" ]] || { echo "Invalid --model-path (missing config.json)" >&2; exit 2; }
[[ -n "${VIDEO_ROOT}" && -d "${VIDEO_ROOT}" ]] || { echo "Missing --video-root directory" >&2; exit 2; }

if (( DRY_RUN )); then
  printf 'ProactiveVideoQA: WEB=2fps, EGO/TV/VAD=1fps, history_frames=30, videos=%s\n' "${VIDEO_ROOT}"
  exit 0
fi

if (( ! INFERENCE_ONLY )) && [[ -z "${LIMIT}" ]]; then
  if [[ -z "${JUDGE_MODEL}" || -z "${API_BASE}" || -z "${API_KEY}" ]]; then
    echo "--judge-model, --api-base, and --api-key are required for ProactiveVideoQA scoring (or pass --inference-only to run inference without scoring)." >&2
    exit 2
  fi
fi

FFMPEG_BIN="$(command -v ffmpeg || true)"
if [[ -z "${FFMPEG_BIN}" ]]; then
  if [[ -x "${EVAL_ROOT}/env/ffmpeg612/bin/ffmpeg" ]]; then
    FFMPEG_BIN="${EVAL_ROOT}/env/ffmpeg612/bin/ffmpeg"
  elif command -v conda >/dev/null 2>&1; then
    bash "${EVAL_ROOT}/env/install_ffmpeg.sh"
    FFMPEG_BIN="${EVAL_ROOT}/env/ffmpeg612/bin/ffmpeg"
  else
    echo "ffmpeg was not found on PATH" >&2
    exit 2
  fi
fi

PVQA_ROOT="${OUTPUT_ROOT}/ProactiveVideoQA"
WEB_RUN="${PVQA_ROOT}/web_2fps"
REST_RUN="${PVQA_ROOT}/rest_1fps"
MIXED_RUN="${PVQA_ROOT}/mixed"

mkdir -p "${PVQA_ROOT}"
ensure_local_server "${PYTHON_BIN}" "${MODEL_PATH}" "${SERVER_HOST}" "${SERVER_PORT}" "${GPU_ID}" "${OUTPUT_ROOT}" "${OUTPUT_ROOT}" "${PVQA_ROOT}/model_server.log"

COMMON=(--model ours --model-path "${MODEL_PATH}" --server-host "${SERVER_HOST}" --server-port "${SERVER_PORT}"
  --data-root "${HERE}/annotations" --video-root "${VIDEO_ROOT}" --history-frames 30
  --retain-frames 10 --ffmpeg-bin "${FFMPEG_BIN}"
  --max-tokens 256 --temperature 0.7 --top-p 0.8 --top-k 20
  --repetition-penalty 1 --presence-penalty 0
  --image-max-pixels 786432 --image-short-edge 480)
WEB_ARGS=("${COMMON[@]}" --run-dir "${WEB_RUN}" --datasets WEB
  --frame-cache-root "${OUTPUT_ROOT}/cache/pvqa_web_2fps")
REST_ARGS=("${COMMON[@]}" --run-dir "${REST_RUN}" --datasets EGO TV VAD
  --frame-cache-root "${OUTPUT_ROOT}/cache/pvqa_rest_1fps" --protocol-profile ours_continuous)
if [[ -n "${LIMIT}" ]]; then
  WEB_ARGS+=(--limit-samples "${LIMIT}")
  REST_ARGS+=(--limit-samples "${LIMIT}")
fi

"${PYTHON_BIN}" "${HERE}/evaluate_2fps.py" "${WEB_ARGS[@]}"
"${PYTHON_BIN}" "${HERE}/evaluate.py" "${REST_ARGS[@]}"
"${PYTHON_BIN}" "${HERE}/merge_mixed.py" --web-run "${WEB_RUN}" --rest-run "${REST_RUN}" --output "${MIXED_RUN}"
stop_local_server

if (( ! INFERENCE_ONLY )) && [[ -z "${LIMIT}" ]]; then
  SCORE_ARGS=(--run-dir "${MIXED_RUN}" --data-root "${HERE}/annotations"
    --official-script "${HERE}/official/judge_llm_scores_openai.py"
    --judge-model "${JUDGE_MODEL}" --api-base "${API_BASE}" --api-key "${API_KEY}"
    --workers "${JUDGE_WORKERS}")
  [[ -z "${API_VERSION}" ]] || SCORE_ARGS+=(--api-version "${API_VERSION}")
  "${PYTHON_BIN}" -B "${HERE}/score_mixed.py" "${SCORE_ARGS[@]}"
fi
