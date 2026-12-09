"""OVOBench causal frame extraction."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path


FFMPEG_BIN = Path(__file__).resolve().parents[1] / "env" / "ffmpeg243" / "bin"
DEFAULT_FFMPEG = FFMPEG_BIN / "ffmpeg"
DEFAULT_FFPROBE = FFMPEG_BIN / "ffprobe"
WINDOW_SECONDS = 30
SHORT_EDGE = 480
SELECTION = "last_up_to_30_seconds_at_1fps_no_future_no_padding"


@dataclass(frozen=True)
class StreamInfo:
    width: int
    height: int
    duration: float
    fps: float


@dataclass(frozen=True)
class FrameWindow:
    paths: tuple[Path, ...]
    sample_start: float
    visible_end: float
    source_duration: float


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _tool(name: str, default: Path) -> str:
    configured = os.environ.get(f"OVO_{name.upper()}")
    if configured:
        candidate = Path(configured)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        found = shutil.which(configured)
        if found:
            return found
        raise FileNotFoundError(f"OVO_{name.upper()} is not executable: {configured}")
    if default.is_file() and os.access(default, os.X_OK):
        return str(default)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"{name} not found; run Eval_Benchmark/env/install_ffmpeg.sh or set OVO_{name.upper()}"
    )


def ffmpeg() -> str:
    return _tool("ffmpeg", DEFAULT_FFMPEG)


def ffprobe() -> str:
    return _tool("ffprobe", DEFAULT_FFPROBE)


def check_ffmpeg() -> dict[str, str]:
    tools = {}
    for name, binary in (("ffmpeg", ffmpeg()), ("ffprobe", ffprobe())):
        banner = subprocess.run([binary, "-version"], check=True, capture_output=True, text=True)
        first_line = banner.stdout.splitlines()[0] if banner.stdout else ""
        tools[name] = Path(binary).name
        tools[f"{name}_version"] = first_line
    return tools


def probe(source: Path) -> StreamInfo:
    completed = subprocess.run(
        [ffprobe(), "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height,nb_frames,avg_frame_rate,duration", "-of", "json", str(source)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(completed.stdout)["streams"][0]
    numerator, denominator = str(stream.get("avg_frame_rate") or "0/1").split("/", 1)
    fps = float(numerator) / float(denominator) if float(denominator) else 0.0
    duration = float(stream.get("duration") or 0.0)
    if duration <= 0 and fps > 0:
        frames = str(stream.get("nb_frames") or "0")
        duration = int(frames) / fps if frames.isdigit() else 0.0
    width, height = int(stream["width"]), int(stream["height"])
    if min(width, height) < 1 or duration <= 0 or fps <= 0:
        raise ValueError(f"invalid OVO video stream metadata: {source}")
    return StreamInfo(width, height, duration, fps)


def _even(value: float) -> int:
    return max(2, int(round(value / 2.0)) * 2)


def scale_filter(info: StreamInfo) -> str:
    if info.width >= info.height:
        return f"scale={_even(info.width * SHORT_EDGE / info.height)}:{SHORT_EDGE}"
    return f"scale={SHORT_EDGE}:{_even(info.height * SHORT_EDGE / info.width)}"


def _extract(source: Path, info: StreamInfo, directory: Path) -> list[Path]:
    """Decode the final 30 seconds once and cache the extracted JPEG frames."""
    frames = sorted(directory.glob("frame_*.jpg"))
    manifest = directory / "frames.json"
    if manifest.is_file() and frames:
        record = json.loads(manifest.read_text(encoding="utf-8"))
        if [row["name"] for row in record["frames"]] == [frame.name for frame in frames] and all(
            _sha256(frame) == row["sha256"] for frame, row in zip(frames, record["frames"])
        ):
            return frames
    directory.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{directory.name}.tmp-", dir=directory.parent))
    try:
        start = max(0.0, info.duration - WINDOW_SECONDS)
        command = [
            ffmpeg(), "-y", "-threads", "1", "-ss", f"{start:.6f}", "-i", str(source), "-an",
            "-vf", f"setpts=PTS-STARTPTS,fps=1:round=down,{scale_filter(info)}",
            "-frames:v", str(WINDOW_SECONDS), "-q:v", "2", "-threads", "1",
            str(temporary / "frame_%03d.jpg"),
        ]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        written = sorted(temporary.glob("frame_*.jpg"))
        if not 1 <= len(written) <= WINDOW_SECONDS:
            raise RuntimeError(f"expected 1..{WINDOW_SECONDS} OVO frames, got {len(written)}: {source.name}")
        (temporary / "frames.json").write_text(json.dumps({
            "source": source.name,
            "source_stream_duration": info.duration,
            "sample_start": start,
            "frames": [{"name": frame.name, "sha256": _sha256(frame)} for frame in written],
        }, indent=2) + "\n", encoding="utf-8")
        if directory.exists():
            shutil.rmtree(directory)
        os.replace(temporary, directory)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)
    return sorted(directory.glob("frame_*.jpg"))


def recent_frames(source: Path, cutoff_second: float, cache_root: Path) -> FrameWindow:
    """Return causal frames for one OVO call ending at ``ceil(realtime)``."""
    info = probe(source)
    start = max(0.0, info.duration - WINDOW_SECONDS)
    end = min(info.duration, float(cutoff_second))
    decoded = _extract(source, info, cache_root / source.stem)
    period = 1.0 / info.fps
    kept = [frame for index, frame in enumerate(decoded) if start + index + period < end - 1e-8]
    if not kept:
        raise ValueError(f"no causal OVO frame before cutoff {cutoff_second}: {source.name}")
    return FrameWindow(tuple(kept), start, end, info.duration)


def official_cutoff(realtime) -> int:
    return math.ceil(float(realtime))
