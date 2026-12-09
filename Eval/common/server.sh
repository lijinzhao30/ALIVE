#!/usr/bin/env bash
# Shared local loopback vLLM server lifecycle helper for benchmark runners.

ALIVE_SERVER_PID=""

stop_local_server() {
  if [[ -n "${ALIVE_SERVER_PID}" ]]; then
    kill -TERM "${ALIVE_SERVER_PID}" 2>/dev/null || true
    wait "${ALIVE_SERVER_PID}" 2>/dev/null || true
    ALIVE_SERVER_PID=""
  fi
}

ensure_local_server() {
  local python_bin="$1"
  local model_path="$2"
  local host="$3"
  local port="$4"
  local gpu_id="$5"
  local allowed_media_root="$6"
  local output_root="$7"
  local log_file="$8"
  local common_dir
  common_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

  if "${python_bin}" "${common_dir}/wait_server.py" --host "${host}" --port "${port}" --timeout 0 >/dev/null 2>&1; then
    return 0
  fi

  mkdir -p "$(dirname "${log_file}")" "${allowed_media_root}" "${output_root}"
  local resolved_media_root normalized_model
  resolved_media_root="$("${python_bin}" -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "${allowed_media_root}")"
  normalized_model="$("${python_bin}" "${common_dir}/prepare_model_for_vllm.py" "${model_path}" "${output_root}/.model_links")"

  CUDA_VISIBLE_DEVICES="${gpu_id}" "${python_bin}" -m vllm.entrypoints.openai.api_server \
    --model "${normalized_model}" --served-model-name ours --host "${host}" --port "${port}" \
    --allowed-local-media-path "${resolved_media_root}" --gpu-memory-utilization 0.85 \
    --max-model-len 65536 --max-num-seqs 8 --limit-mm-per-prompt '{"image":256,"video":1}' \
    --enable-prefix-caching --enable-chunked-prefill >"${log_file}" 2>&1 &
  ALIVE_SERVER_PID=$!
  trap stop_local_server EXIT INT TERM

  if ! "${python_bin}" "${common_dir}/wait_server.py" --host "${host}" --port "${port}"; then
    echo "Model server failed to start; inspect ${log_file}" >&2
    stop_local_server
    return 1
  fi
}
