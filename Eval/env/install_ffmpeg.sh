#!/usr/bin/env bash
# Install the FFmpeg builds used by StreamingBench and OVOBench frame extraction:
#   env/ffmpeg612/bin/{ffmpeg,ffprobe}  conda-forge ffmpeg=6.1.2=gpl_hdfc89ed_706
#   env/ffmpeg243/bin/{ffmpeg,ffprobe}  FFmpeg n2.4.3 built from source with yasm 1.3.0
set -euo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ENV_ROOT="${HERE}"
CONDA_BIN="${CONDA_BIN:-$(command -v conda || true)}"
JOBS="${JOBS:-$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)}"
[[ -x "${CONDA_BIN}" ]] || { echo "conda is required (set CONDA_BIN)" >&2; exit 2; }

verify_sha256() {
  local expected="$1"
  local file="$2"
  if command -v sha256sum >/dev/null 2>&1; then
    echo "${expected}  ${file}" | sha256sum -c -
  else
    echo "${expected}  ${file}" | shasum -a 256 -c -
  fi
}

FF612="${ENV_ROOT}/ffmpeg612"
if [[ ! -x "${FF612}/bin/ffmpeg" ]]; then
  "${CONDA_BIN}" create -y -q -p "${FF612}" -c conda-forge --override-channels \
    "ffmpeg=6.1.2=gpl_hdfc89ed_706"
fi

FF243="${ENV_ROOT}/ffmpeg243"
SOURCE_URL="https://github.com/FFmpeg/FFmpeg/archive/refs/tags/n2.4.3.tar.gz"
SOURCE_SHA256="b49cbefae0a11dff0a4e8761d990bfba8a37d50476c6ef09c6adb13b5ac6a8cc"
if [[ ! -x "${FF243}/bin/ffmpeg" ]]; then
  TOOLS="${ENV_ROOT}/build-tools"
  [[ -x "${TOOLS}/bin/yasm" ]] || "${CONDA_BIN}" create -y -q -p "${TOOLS}" \
    -c conda-forge --override-channels yasm=1.3.0 make
  BUILD="$(mktemp -d "${ENV_ROOT}/.build-ffmpeg243.XXXXXX")"
  trap 'rm -rf "${BUILD}"' EXIT
  curl -fsSL -o "${BUILD}/n2.4.3.tar.gz" "${SOURCE_URL}"
  verify_sha256 "${SOURCE_SHA256}" "${BUILD}/n2.4.3.tar.gz"
  tar -xzf "${BUILD}/n2.4.3.tar.gz" -C "${BUILD}"
  (
    cd "${BUILD}/FFmpeg-n2.4.3"
    echo 2.4.3 > VERSION
    export PATH="${TOOLS}/bin:${PATH}"
    ./configure --prefix="${FF243}" --enable-gpl --disable-doc --disable-ffplay \
      --disable-ffserver --enable-static --disable-shared \
      --extra-cflags="-fcommon -Wno-error -std=gnu89"
    make -j"${JOBS}"
    make install
  )
fi

"${FF612}/bin/ffmpeg" -version | head -1
"${FF243}/bin/ffmpeg" -version | head -1
"${FF243}/bin/ffprobe" -version | head -1
