"""ALIVE input/output converter for IPIBench."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import ParsedOutput, parse_output


DEFAULT_SYSTEM_PROMPT_FILE = Path(__file__).resolve().parents[2] / "common" / "ours_system.json"
SYSTEM_PROMPT_PROFILE = "common/ours_system.json"
SILENCE_TOKEN = "</silence>"
RESPONSE_TOKEN = "</response>"
INPUT_FORMAT = "no_time/query-before-image"
GENERATION_DEFAULTS = (0.7, 0.8, 20, 786432)
MAX_TOKENS_DEFAULT = 128
IMAGE_SHORT_EDGE = 0


def system_prompt() -> str:
    value = json.loads(DEFAULT_SYSTEM_PROMPT_FILE.read_text(encoding="utf-8"))
    return value["system"] if isinstance(value, dict) else str(value)


def adapt_query(text: str) -> str:
    return text


def user_content(
    frame_uri: str | None,
    query: str,
    relative_second: int,
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    if query:
        content.append({"type": "text", "text": query + "\n" if frame_uri else query})
    if frame_uri:
        content.append({"type": "image_url", "image_url": {"url": frame_uri}})
    return content


def query_content(query: str) -> list[dict[str, str]]:
    return [{"type": "text", "text": query}]


def convert_request_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return messages


def parse_model_output(raw: str | None) -> ParsedOutput:
    return parse_output(raw, unmarked_response=False)


def history_content(output: ParsedOutput) -> str:
    return output.normalized
