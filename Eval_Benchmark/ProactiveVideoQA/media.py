"""Content-hashed 1 FPS frame cache for ProactiveVideoQA."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from frame_sampling import extract_explicit_frames


SAMPLING_VERSION = 1


@dataclass(frozen=True)
class FrameSequence:
    paths: tuple[Path, ...]
    sha256: tuple[str, ...]
    cache_key: str
    manifest_path: Path
    manifest_sha256: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _frame_identity(video: Path, until: float) -> dict:
    stat = video.stat()
    return {
        "schema_version": SAMPLING_VERSION,
        "source": video.name,
        "source_size": stat.st_size,
        "until": round(float(until), 6),
        "fps": 1.0,
        "jpeg_quality": 3,
    }


def _frame_cache_key(identity: dict) -> str:
    encoded = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validated_sequence(directory: Path, identity: dict) -> FrameSequence | None:
    manifest_path = directory / "frames.json"
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("identity") != identity:
        return None
    paths = tuple(directory / item["name"] for item in manifest.get("frames", []))
    hashes = tuple(item["sha256"] for item in manifest.get("frames", []))
    if not paths or any(not path.is_file() for path in paths):
        return None
    if any(_sha256(path) != expected for path, expected in zip(paths, hashes)):
        return None
    return FrameSequence(
        paths=paths,
        sha256=hashes,
        cache_key=_frame_cache_key(identity),
        manifest_path=manifest_path,
        manifest_sha256=_sha256(manifest_path),
    )


def extract_frames(video: Path, target: Path, until: float, ffmpeg_bin: str) -> list[Path]:
    return extract_explicit_frames(
        video, target, until, 1.0, ffmpeg_bin, selection="round_near",
    )


def shared_frame_sequence(
    video: Path,
    cache_root: Path,
    until: float,
    ffmpeg_bin: str,
) -> FrameSequence:
    """Materialize and validate a 1 FPS JPEG frame sequence."""
    identity = _frame_identity(video, until)
    key = _frame_cache_key(identity)
    destination = cache_root / key[:2] / key
    destination.parent.mkdir(parents=True, exist_ok=True)
    validated = _validated_sequence(destination, identity)
    if validated is not None:
        return validated

    lock_path = destination.with_suffix(".lockdir")
    acquired = False
    for _ in range(3000):
        try:
            lock_path.mkdir()
            acquired = True
            break
        except FileExistsError:
            validated = _validated_sequence(destination, identity)
            if validated is not None:
                return validated
            time.sleep(0.2)
    if not acquired:
        raise TimeoutError(f"timed out waiting for 1 FPS frame cache lock: {lock_path}")

    try:
        validated = _validated_sequence(destination, identity)
        if validated is not None:
            return validated

        temporary = Path(tempfile.mkdtemp(
            prefix=f".{destination.name}.tmp-", dir=destination.parent
        ))
        try:
            frames = extract_frames(video, temporary, until, ffmpeg_bin)
            manifest = {
                "identity": identity,
                "selection": "explicit_source_frame_1fps_round_near",
                "frames": [
                    {"name": frame.name, "sha256": _sha256(frame), "bytes": frame.stat().st_size}
                    for frame in frames
                ],
            }
            (temporary / "frames.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            if destination.exists():
                shutil.rmtree(destination)
            os.replace(temporary, destination)
            validated = _validated_sequence(destination, identity)
            if validated is None:
                raise RuntimeError(f"1 FPS frame cache validation failed: {destination}")
            return validated
        finally:
            if temporary.exists():
                shutil.rmtree(temporary, ignore_errors=True)
    finally:
        lock_path.rmdir()
