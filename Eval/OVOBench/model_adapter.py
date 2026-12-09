"""ALIVE request adapter for OVOBench."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common.local_chat import LocalChatClient
from common.ours import system_prompt
from frames import SELECTION, recent_frames


ROOT = HERE
SETTING = "OVO_training_system-on_short480_px786432"
VIDEO_INPUT_INTERFACE = "tail30_1fps"
MESSAGE_FORMAT = "streaming_multiturn"
MAX_PIXELS = 786432
MAX_TOKENS = 128
TEMPERATURE = 0.7
TOP_P = 0.8
TOP_K = 20
REQUEST_PARAMETERS = {
    "max_pixels": MAX_PIXELS,
    "max_pixels_scope": "per_image",
    "max_tokens": MAX_TOKENS,
    "temperature": TEMPERATURE,
    "top_p": TOP_P,
    "top_k": TOP_K,
}


def build_messages(frames: list[Path], prompt: str) -> list[dict[str, Any]]:
    def image(path: Path) -> dict[str, Any]:
        return {"type": "image_url", "image_url": {"url": path.resolve().as_uri()}}

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt()}]
    for frame in frames[:-1]:
        messages.append({"role": "user", "content": [image(frame)]})
        messages.append({"role": "assistant", "content": "</silence>"})
    messages.append({"role": "user", "content": [{"type": "text", "text": prompt}, image(frames[-1])]})
    return messages


def scorable_text(raw: str) -> str:
    if "</response>" in raw:
        raw = raw.rsplit("</response>", 1)[1]
    return raw.replace("</silence>", "").replace("<|im_end|>", "").strip()


class OursOVOAdapter:
    def __init__(self, server_host: str, server_port: int, frame_cache: Path) -> None:
        self.client = LocalChatClient(server_host, server_port)
        self.frame_cache = frame_cache

    def run(self, video_path: Path, prompt: str, cutoff: int) -> tuple[str, dict[str, Any]]:
        window = recent_frames(video_path, cutoff, self.frame_cache)
        messages = build_messages(list(window.paths), prompt)
        raw = self.client.generate(
            messages, max_tokens=MAX_TOKENS, temperature=TEMPERATURE,
            top_p=TOP_P, top_k=TOP_K, max_pixels=MAX_PIXELS,
        )
        answer = scorable_text(raw)
        audit = {
            "source_stem": video_path.stem,
            "official_visible_end": cutoff,
            "visible_end": window.visible_end,
            "sample_start": window.sample_start,
            "frame_selection": SELECTION,
            "frame_count": len(window.paths),
            "frames": [hashlib.sha256(path.read_bytes()).hexdigest() for path in window.paths],
            "message_count": len(messages),
            "raw_output": raw,
            "scorable_output": answer,
        }
        return answer, audit
