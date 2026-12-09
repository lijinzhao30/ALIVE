"""OURS-only local model boundary for IPIBench."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common.local_chat import LocalChatClient
from converter import get_converter


class IPIClient:
    def __init__(self, args: Any) -> None:
        self.client = LocalChatClient(args.server_host, args.server_port)
        self.max_tokens = args.max_tokens
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.image_max_pixels = args.image_max_pixels
        self.converter = get_converter("ours")
        self.last_trace: dict[str, Any] = {}

    def begin_sample(self) -> None:
        self.last_trace = {}

    def run(self, messages: list[dict[str, Any]]):
        messages = self.converter.convert_request_messages(messages)
        raw = self.client.generate(
            messages, max_tokens=self.max_tokens, temperature=self.temperature,
            top_p=self.top_p, top_k=self.top_k, max_pixels=self.image_max_pixels,
        )
        output = self.converter.parse_model_output(raw)
        self.last_trace = {"raw_output": raw, "parsed_action": output.action}
        return output
