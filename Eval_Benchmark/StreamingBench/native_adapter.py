"""ALIVE request adapter for StreamingBench."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import Any

from PIL import Image


HERE = Path(__file__).resolve().parent
PACKAGE_ROOT = HERE.parent
sys.path.insert(0, str(PACKAGE_ROOT))

from common.local_chat import LocalChatClient, parse_output
from common.ours import streaming_messages


ROOT = HERE
SETTING = "native_recent30_short448_greedy"
COMMON_IMAGE_MAX_PIXELS = 786432
MAX_TOKENS = 128
INPUT_FORMAT = "streaming-multiturn/query-before-final-image/no-timestamp"
OUTPUT_FORMAT = "</response> text or </silence>"


class NativeAdapter:
    def __init__(self, server_host: str, server_port: int) -> None:
        self.client = LocalChatClient(server_host, server_port)
        self._trace_local = threading.local()

    @property
    def last_trace(self) -> dict[str, Any]:
        return getattr(self._trace_local, "value", {})

    @last_trace.setter
    def last_trace(self, value: dict[str, Any]) -> None:
        self._trace_local.value = value

    def run_frames(self, window, prompt: str) -> str:
        frames = list(window.paths)
        messages = streaming_messages(frames, prompt)
        image_sizes = []
        for path in frames:
            with Image.open(path) as image:
                image_sizes.append(list(image.size))
        max_pixels = max(COMMON_IMAGE_MAX_PIXELS, max(width * height for width, height in image_sizes))
        raw = self.client.generate(
            messages, max_tokens=MAX_TOKENS, temperature=0.0, top_p=1.0, top_k=None,
            max_pixels=max_pixels,
        )
        parsed = parse_output(raw)
        answer = parsed.text if parsed.action == "response" else ""
        self.last_trace = {
            "raw_output": raw,
            "scorable_output": answer,
            "parsed_action": parsed.action,
            "message_count": len(messages),
            "image_count": len(frames),
            "image_sizes": image_sizes,
            "effective_max_pixels": max_pixels,
        }
        return answer
