"""Minimal client for the local loopback vLLM server."""

from __future__ import annotations

import http.client
import json
from dataclasses import dataclass
from typing import Any


LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


@dataclass(frozen=True)
class ParsedOutput:
    action: str
    text: str
    normalized: str
    raw: str


def parse_output(raw: str | None) -> ParsedOutput:
    text = str(raw or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    lowered = text.casefold()
    response_at = lowered.find("</response>")
    silence_at = lowered.find("</silence>")
    candidates = [(response_at, "response", "</response>"), (silence_at, "silence", "</silence>")]
    candidates = [item for item in candidates if item[0] >= 0]
    if candidates:
        position, action, marker = min(candidates)
        if action == "silence":
            return ParsedOutput("silence", "", "</silence>", text)
        body = text[position + len(marker) :].strip()
        normalized = "</response>" if not body else f"</response> {body}"
        return ParsedOutput("response", body, normalized, text)
    return ParsedOutput("invalid" if text else "silence", "", "</silence>", text)


class LocalChatClient:
    """OpenAI-compatible chat transport restricted to a local loopback server."""

    def __init__(self, host: str, port: int, model: str = "ours", timeout: int = 3600) -> None:
        if host not in LOOPBACK_HOSTS:
            raise ValueError(f"server host must be loopback-only, got {host!r}")
        if not 1 <= int(port) <= 65535:
            raise ValueError("server port must be in 1..65535")
        self.host = host
        self.port = int(port)
        self.model = model
        self.timeout = timeout

    def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float | None = 1.0,
        top_k: int | None = None,
        max_pixels: int = 786432,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "skip_special_tokens": False,
            "mm_processor_kwargs": {"max_pixels": max_pixels},
        }
        if top_p is not None:
            payload["top_p"] = top_p
        if top_k is not None:
            payload["top_k"] = top_k
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        try:
            connection.request(
                "POST", "/v1/chat/completions", body=body,
                headers={"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            value = json.loads(response.read().decode("utf-8"))
        finally:
            connection.close()
        if response.status != 200:
            raise RuntimeError(f"local model server returned {response.status}: {value}")
        return str(value["choices"][0]["message"].get("content") or "")


def image_part(path) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": path.resolve().as_uri()}}


def video_part(path, frame_count: int) -> dict[str, Any]:
    return {
        "type": "video_url",
        "video_url": {"url": path.resolve().as_uri()},
        "num_frames": frame_count,
    }
