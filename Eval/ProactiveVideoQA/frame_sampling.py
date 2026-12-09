"""Version-independent causal frame selection for ProactiveVideoQA."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from bisect import bisect_left, bisect_right
from decimal import Decimal, InvalidOperation, ROUND_FLOOR
from pathlib import Path


_TIMESTAMP_FIELDS = (
    "best_effort_timestamp_time",
    "pkt_pts_time",
    "pkt_dts_time",
)
_TICK_EPSILON_SECONDS = Decimal("0.000001")


def ffprobe_for(ffmpeg_bin: str) -> str:
    """Return the ffprobe installed beside the requested ffmpeg binary."""
    ffmpeg = Path(ffmpeg_bin)
    sibling = ffmpeg.with_name("ffprobe")
    if sibling.is_file():
        return str(sibling)
    if ffmpeg.parent != Path("."):
        raise FileNotFoundError(f"ffprobe must be installed beside ffmpeg: {sibling}")
    discovered = shutil.which("ffprobe")
    if discovered is None:
        raise FileNotFoundError("ffprobe was not found on PATH")
    return discovered


def _probe_timeline(
    video: Path, ffmpeg_bin: str,
) -> tuple[tuple[Decimal, ...], Decimal | None]:
    """Read displayed-frame timestamps and the video-stream duration."""
    completed = subprocess.run([
        ffprobe_for(ffmpeg_bin), "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "frame=best_effort_timestamp_time,pkt_pts_time,pkt_dts_time:stream=duration",
        "-of", "json", str(video),
    ], check=True, stdout=subprocess.PIPE, text=True)
    payload = json.loads(completed.stdout)
    timestamps: list[Decimal] = []
    for frame_number, frame in enumerate(payload.get("frames", [])):
        raw = next(
            (frame.get(field) for field in _TIMESTAMP_FIELDS
             if frame.get(field) not in (None, "N/A")),
            None,
        )
        if raw is None:
            raise ValueError(f"frame {frame_number} has no presentation timestamp: {video.name}")
        try:
            timestamps.append(Decimal(str(raw)))
        except InvalidOperation as error:
            raise ValueError(
                f"invalid presentation timestamp {raw!r} at frame {frame_number}: {video.name}"
            ) from error
    if not timestamps:
        raise ValueError(f"ffprobe found no displayed video frames: {video.name}")
    if any(later < earlier for earlier, later in zip(timestamps, timestamps[1:])):
        raise ValueError(f"non-monotonic displayed-frame timestamps: {video.name}")
    raw_duration = next((
        stream.get("duration") for stream in payload.get("streams", [])
        if stream.get("duration") not in (None, "N/A")
    ), None)
    duration = Decimal(str(raw_duration)) if raw_duration is not None else None
    return tuple(timestamps), duration


def presentation_timestamps(video: Path, ffmpeg_bin: str) -> tuple[Decimal, ...]:
    """Read presentation timestamps for every displayed video frame."""
    return _probe_timeline(video, ffmpeg_bin)[0]


def source_frame_indices(
    timestamps: tuple[Decimal, ...], until: float, fps: float,
    selection: str = "at_or_before", source_duration: Decimal | None = None,
) -> tuple[int, ...]:
    """Resolve benchmark ticks to explicit displayed source-frame numbers."""
    if until < 0 or fps <= 0:
        raise ValueError(f"invalid sampling horizon/fps: until={until}, fps={fps}")
    if selection not in {"at_or_before", "round_near"}:
        raise ValueError(f"unknown frame-selection rule: {selection}")
    decimal_fps = Decimal(str(fps))
    if selection == "round_near" and source_duration is not None:
        output_duration = min(source_duration, Decimal(str(until)) + Decimal(1))
        count = int((output_duration * decimal_fps + Decimal("0.5")).to_integral_value(
            rounding=ROUND_FLOOR
        ))
        count = max(1, count)
    else:
        count = int(float(until) * float(fps)) + 1
    indices: list[int] = []
    for tick_number in range(count):
        tick = Decimal(tick_number) / decimal_fps
        if selection == "at_or_before":
            index = bisect_right(timestamps, tick + _TICK_EPSILON_SECONDS) - 1
        else:
            next_boundary = tick + Decimal("0.5") / decimal_fps
            index = bisect_left(timestamps, next_boundary) - 1
        indices.append(max(0, index))
    return tuple(indices)


def extract_explicit_frames(
    video: Path, target: Path, until: float, fps: float, ffmpeg_bin: str,
    selection: str = "at_or_before",
) -> list[Path]:
    """Extract benchmark ticks by explicit source-frame number."""
    if not video.is_file():
        raise FileNotFoundError(video)
    timestamps, source_duration = _probe_timeline(video, ffmpeg_bin)
    indices = source_frame_indices(
        timestamps, until, fps, selection, source_duration=source_duration,
    )
    unique_indices = tuple(dict.fromkeys(indices))
    target.mkdir(parents=True, exist_ok=True)
    extraction_dir = Path(tempfile.mkdtemp(prefix=".selected-", dir=target))
    try:
        expression = "+".join(f"eq(n\\,{index})" for index in unique_indices)
        subprocess.run([
            ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(video), "-vf", f"select={expression}",
            "-vsync", "0", "-q:v", "3", "-frames:v", str(len(unique_indices)),
            str(extraction_dir / "selected_%06d.jpg"),
        ], check=True)
        selected = sorted(extraction_dir.glob("selected_*.jpg"))
        if len(selected) != len(unique_indices):
            raise ValueError(
                f"frame extraction count mismatch for {video.name}: "
                f"expected {len(unique_indices)}, got {len(selected)}"
            )
        encoded_by_index = dict(zip(unique_indices, selected))
        frames: list[Path] = []
        for output_number, source_index in enumerate(indices, start=1):
            output = target / f"frame_{output_number:06d}.jpg"
            shutil.copyfile(encoded_by_index[source_index], output)
            frames.append(output)
        return frames
    finally:
        shutil.rmtree(extraction_dir, ignore_errors=True)
