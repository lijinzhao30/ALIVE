"""Deterministic frame-window sampling for StreamingBench."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


SAMPLING_VERSION = 1
FRAME_MODES = ("recent30",)


@dataclass(frozen=True)
class FrameWindow:
    paths: tuple[Path, ...]
    cache_key: str
    manifest_path: Path
    manifest_sha256: str
    start: float
    end: float
    mode: str
    requested_start: float | None = None
    requested_end: float | None = None
    source_duration: float | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


_ENV = Path(__file__).resolve().parents[1] / "env"
DEFAULT_TOOLS = {
    "ffmpeg": _ENV / "ffmpeg612" / "bin" / "ffmpeg",
    "ffprobe": _ENV / "ffmpeg243" / "bin" / "ffprobe",
    "clamped_ffmpeg": _ENV / "ffmpeg243" / "bin" / "ffmpeg",
}
FALLBACK_PROGRAMS = {
    "ffmpeg": "ffmpeg",
    "ffprobe": "ffprobe",
    "clamped_ffmpeg": "ffmpeg",
}


def _tool(name: str) -> str:
    configured = os.environ.get(f"STREAMINGBENCH_{name.upper()}")
    if configured:
        candidate = Path(configured)
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        found = shutil.which(configured)
        if found:
            return found
        raise FileNotFoundError(f"STREAMINGBENCH_{name.upper()} is not executable: {configured}")
    default = DEFAULT_TOOLS[name]
    if default.is_file() and os.access(default, os.X_OK):
        return str(default)
    found = shutil.which(FALLBACK_PROGRAMS[name])
    if found:
        return found
    raise FileNotFoundError(
        f"{name} not found; run Eval_Benchmark/env/install_ffmpeg.sh or set STREAMINGBENCH_{name.upper()}"
    )


def _version(binary: str) -> str:
    banner = subprocess.run([binary, "-version"], check=True, capture_output=True, text=True)
    return banner.stdout.splitlines()[0] if banner.stdout else ""


def check_ffmpeg() -> dict[str, str]:
    tools = {}
    for name in ("ffmpeg", "ffprobe", "clamped_ffmpeg"):
        binary = _tool(name)
        tools[name] = Path(binary).name
        tools[f"{name}_version"] = _version(binary)
    return tools


def _video_info(source: Path) -> tuple[int, int]:
    completed = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height", "-of", "json", str(source)],
        check=True, capture_output=True, text=True,
    )
    stream = json.loads(completed.stdout)["streams"][0]
    width, height = int(stream["width"]), int(stream["height"])
    if width < 1 or height < 1:
        raise ValueError(f"invalid video dimensions: {source.name}")
    return width, height


def _video_duration(source: Path) -> float:
    completed = subprocess.run(
        [_tool("ffprobe"), "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(source)],
        check=True, capture_output=True, text=True,
    )
    duration = float(completed.stdout.strip())
    if duration <= 0:
        raise ValueError(f"invalid video duration: {source.name}")
    return duration


def _multiple(value: float, base: int = 28) -> int:
    return max(base, int(round(value / base)) * base)


def _scale_filter(source: Path, short_edge: int) -> str:
    if short_edge == 0:
        return "null"
    if short_edge < 28:
        raise ValueError("short_edge must be at least 28")
    width, height = _video_info(source)
    if width >= height:
        return f"scale={_multiple(width * short_edge / height)}:{short_edge}"
    return f"scale={short_edge}:{_multiple(height * short_edge / width)}"


def _identity(source: Path, start: float, end: float, mode: str, short_edge: int,
              causal: bool = False) -> dict[str, Any]:
    stat = source.stat()
    identity: dict[str, Any] = {
        "schema_version": SAMPLING_VERSION,
        "source": source.name,
        "source_size": stat.st_size,
        "start": round(float(start), 6),
        "end": round(float(end), 6),
        "mode": mode,
        "short_edge": short_edge,
    }
    if causal:
        identity["fps_rounding"] = "up"
        identity["time_grid"] = "start_aligned_seconds"
    return identity


def _cache_key(identity: dict[str, Any]) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate(directory: Path, identity: dict[str, Any]) -> tuple[list[Path], str] | None:
    manifest_path = directory / "frames.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("identity") != identity:
        return None
    frames = [directory / item["name"] for item in manifest.get("frames", [])]
    if not frames or any(not frame.is_file() for frame in frames):
        return None
    if any(_sha256(frame) != item["sha256"] for frame, item in zip(frames, manifest["frames"])):
        return None
    if not 1 <= len(frames) <= 30:
        return None
    return frames, _sha256(manifest_path)


def _extract(source: Path, destination: Path, start: float, end: float,
             mode: str, short_edge: int, causal: bool = False, clamped: bool = False) -> None:
    encoder = _tool("clamped_ffmpeg" if clamped else "ffmpeg")
    duration = end - start
    if duration <= 0:
        raise ValueError(f"frame window requires end > start, got {start}..{end}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        sample_start = max(start, end - 30.0)
        if causal:
            sample_start = max(start, start + math.ceil(end - start) - 30.0)
        sample_duration = end - sample_start
        fps_filter = "fps=1:round=up" if causal else "fps=1:round=down"
        command = [
            encoder, "-v", "error", "-y", "-ss", f"{sample_start:.6f}",
            "-i", str(source), "-t", f"{sample_duration:.6f}", "-an",
            "-vf", f"setpts=PTS-STARTPTS,{fps_filter},{_scale_filter(source, short_edge)}",
            "-frames:v", "30", "-q:v", "2", str(temporary / "frame_%03d.jpg"),
        ]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode:
            for frame in temporary.glob("frame_*.jpg"):
                frame.unlink()
            warmup = min(10.0, sample_start)
            fallback = [
                encoder, "-v", "error", "-y", "-err_detect", "ignore_err",
                "-ss", f"{sample_start - warmup:.6f}", "-i", str(source),
                "-ss", f"{warmup:.6f}", "-t", f"{sample_duration:.6f}", "-an",
                "-vf", f"setpts=PTS-STARTPTS,{fps_filter},{_scale_filter(source, short_edge)}",
                "-frames:v", "30", "-q:v", "2", str(temporary / "frame_%03d.jpg"),
            ]
            completed = subprocess.run(fallback, capture_output=True, text=True)
        if completed.returncode:
            raise subprocess.CalledProcessError(
                completed.returncode, completed.args,
                output=completed.stdout, stderr=completed.stderr[-4000:],
            )
        frames = sorted(temporary.glob("frame_*.jpg"))
        if not 1 <= len(frames) <= 30:
            raise RuntimeError(
                f"invalid extracted frame count for {source.name} ({start}..{end}): {len(frames)}"
            )
        identity = _identity(source, start, end, mode, short_edge, causal)
        manifest = {
            "identity": identity,
            "selection": "last_up_to_30_seconds_at_1fps_no_future_no_padding",
            "frames": [
                {"name": frame.name, "sha256": _sha256(frame), "bytes": frame.stat().st_size}
                for frame in frames
            ],
        }
        (temporary / "frames.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if destination.exists():
            shutil.rmtree(destination)
        os.replace(temporary, destination)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def sample_frame_window(source: Path, start: float, end: float, mode: str,
                        cache_root: Path, short_edge: int = 448, *,
                        causal: bool = False) -> FrameWindow:
    if mode not in FRAME_MODES:
        raise ValueError(f"frame mode must be in {FRAME_MODES}, got {mode}")
    if short_edge != 0 and short_edge < 28:
        raise ValueError("short_edge must be 0 or at least 28")
    requested_start, requested_end = start, end
    source_duration = _video_duration(source)
    end = min(end, source_duration)
    if end <= start:
        raise ValueError(
            f"window outside video duration: requested={requested_start}..{requested_end}, "
            f"duration={source_duration:.6f}, source={source.name}"
        )
    identity = _identity(source, start, end, mode, short_edge, causal)
    key = _cache_key(identity)
    destination = cache_root / f"short{short_edge}" / mode / key[:2] / key
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Use atomic directory creation for concurrent cache locking.
    lock_path = destination.with_suffix(".lockdir")
    acquired = False
    for _ in range(3000):
        try:
            lock_path.mkdir()
            acquired = True
            break
        except FileExistsError:
            validated = _validate(destination, identity)
            if validated is not None:
                frames, manifest_sha256 = validated
                return FrameWindow(
                    paths=tuple(frames), cache_key=key,
                    manifest_path=destination / "frames.json",
                    manifest_sha256=manifest_sha256,
                    start=start, end=end, mode=mode,
                    requested_start=requested_start, requested_end=requested_end,
                    source_duration=source_duration,
                )
            time.sleep(0.2)
    if not acquired:
        raise TimeoutError(f"timed out waiting for frame cache lock: {lock_path}")
    try:
        validated = _validate(destination, identity)
        if validated is None:
            _extract(source, destination, start, end, mode, short_edge, causal,
                     clamped=end < requested_end)
            validated = _validate(destination, identity)
        if validated is None:
            raise RuntimeError(f"frame cache validation failed: {destination}")
    finally:
        lock_path.rmdir()
    frames, manifest_sha256 = validated
    return FrameWindow(
        paths=tuple(frames), cache_key=key,
        manifest_path=destination / "frames.json", manifest_sha256=manifest_sha256,
        start=start, end=end, mode=mode,
        requested_start=requested_start, requested_end=requested_end,
        source_duration=source_duration,
    )
