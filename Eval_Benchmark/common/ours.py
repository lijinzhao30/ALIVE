"""ALIVE message formats and image preprocessing shared across benchmark runners."""

from __future__ import annotations

import base64
import json
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from PIL import Image

from .local_chat import LocalChatClient, ParsedOutput, image_part, parse_output


ROOT = Path(__file__).resolve().parent
SILENCE_TOKEN = "</silence>"
RESPONSE_TOKEN = "</response>"
GENERATION_DEFAULTS = (0.7, 0.8, 20, 786432)
MAX_TOKENS_DEFAULT = 256
INPUT_FORMAT = "no_time/query-before-image"
SYSTEM_PROMPT_PROFILE = "common/ours_system.json"
IMAGE_SHORT_EDGE = int(os.environ.get("ALIVE_IMAGE_SHORT_EDGE", "0"))


def configure_image_short_edge(value: int) -> None:
    """Configure per-run image short-edge resizing and clear the encoded-frame cache."""
    if value < 0:
        raise ValueError("image_short_edge must be non-negative")
    global IMAGE_SHORT_EDGE
    IMAGE_SHORT_EDGE = value
    _frame_data_url.cache_clear()


def system_prompt() -> str:
    value = json.loads((ROOT / "ours_system.json").read_text(encoding="utf-8"))
    return str(value["system"] if isinstance(value, dict) else value)


def user_content(frame_uri: str | None, query: str, relative_second: int = 0) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    if query:
        content.append({"type": "text", "text": query + ("\n" if frame_uri else "")})
    if frame_uri:
        content.append({"type": "image_url", "image_url": {"url": frame_uri}})
    return content


def query_content(query: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": query}]


def adapt_query(text: str) -> str:
    return text


@lru_cache(maxsize=32)
def _frame_data_url(frame_uri: str) -> str:
    """Resize the image short edge before encoding as a data URL for vLLM."""
    path = Path(unquote(urlparse(frame_uri).path))
    with Image.open(path) as image:
        width, height = image.size
        if IMAGE_SHORT_EDGE and min(width, height) != IMAGE_SHORT_EDGE:
            scale = IMAGE_SHORT_EDGE / min(width, height)
            image = image.resize(
                (round(width * scale), round(height * scale)), Image.LANCZOS,
            )
        is_png = path.suffix.lower() == ".png"
        if not is_png and image.mode not in ("RGB", "L"):
            image = image.convert("RGB")
        with BytesIO() as buffer:
            image.save(buffer, format="PNG" if is_png else "JPEG")
            mime = "image/png" if is_png else "image/jpeg"
            payload = base64.b64encode(buffer.getvalue()).decode("ascii")
            return f"data:{mime};base64,{payload}"


def convert_request_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if IMAGE_SHORT_EDGE == 0:
        return messages
    converted = []
    for message in messages:
        content = message["content"]
        if isinstance(content, list):
            content = [
                {
                    "type": "image_url",
                    "image_url": {"url": _frame_data_url(part["image_url"]["url"])},
                }
                if part.get("type") == "image_url" else part
                for part in content
            ]
        converted.append({**message, "content": content})
    return converted


def parse_model_output(raw: str | None) -> ParsedOutput:
    return parse_output(raw)


def history_content(output: ParsedOutput) -> str:
    return output.normalized


def streaming_messages(frames: list[Path], prompt: str) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt()}]
    for index, frame in enumerate(frames):
        query = prompt if index == len(frames) - 1 else ""
        messages.append({
            "role": "user",
            "content": user_content(frame.resolve().as_uri(), query),
        })
        if index < len(frames) - 1:
            messages.append({"role": "assistant", "content": SILENCE_TOKEN})
    return messages


class OursFrameAdapter:
    def __init__(self, host: str, port: int, max_tokens: int = 128) -> None:
        self.client = LocalChatClient(host, port)
        self.max_tokens = max_tokens
        self.last_trace: dict[str, Any] = {}

    def run_frames(self, frames: list[Path], prompt: str, *, greedy: bool = True) -> str:
        raw = self.client.generate(
            convert_request_messages(streaming_messages(frames, prompt)),
            max_tokens=self.max_tokens,
            temperature=0.0 if greedy else GENERATION_DEFAULTS[0],
            top_p=1.0 if greedy else GENERATION_DEFAULTS[1],
            top_k=None if greedy else GENERATION_DEFAULTS[2],
            max_pixels=GENERATION_DEFAULTS[3],
        )
        parsed = parse_output(raw)
        answer = parsed.text if parsed.action == "response" else ""
        self.last_trace = {
            "raw_output": raw,
            "scorable_output": answer,
            "parsed_action": parsed.action,
            "image_count": len(frames),
        }
        return answer


class OursHistoryClient:
    """Client interface shared by multi-turn streaming evaluators."""

    def __init__(self, host: str, port: int, max_tokens: int = 256) -> None:
        self.client = LocalChatClient(host, port)
        self.max_tokens = max_tokens
        self.last_trace: dict[str, Any] = {}

    def begin_sample(self) -> None:
        self.last_trace = {}

    def run(self, messages: list[dict[str, Any]]) -> ParsedOutput:
        raw = self.client.generate(
            convert_request_messages(messages),
            max_tokens=self.max_tokens,
            temperature=GENERATION_DEFAULTS[0],
            top_p=GENERATION_DEFAULTS[1],
            top_k=GENERATION_DEFAULTS[2],
            max_pixels=GENERATION_DEFAULTS[3],
        )
        parsed = parse_output(raw)
        self.last_trace = {"raw_output": raw, "parsed_action": parsed.action}
        return parsed
