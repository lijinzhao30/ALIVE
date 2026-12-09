#!/usr/bin/env python3
"""Concurrent OpenAI-compatible / Azure OpenAI judge for ProactiveVideoQA batch inputs."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from openai import AzureOpenAI, OpenAI


SCORE_PATTERN = re.compile(r"(?<!\d)([123])(?!\d)")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def parse_score(content: str | None) -> int:
    matched = SCORE_PATTERN.search((content or "").strip())
    if not matched:
        raise ValueError(f"Judge model returned no score in {{1, 2, 3}}: {content!r}")
    return int(matched.group(1))


def retry_delay(error: Exception, attempt: int, base_seconds: float) -> float:
    detail = str(error).casefold()
    if "429" in detail or "qpm" in detail or "rate limit" in detail:
        return min(120.0, base_seconds * (2 ** (attempt - 1)))
    return min(30.0, base_seconds * attempt)


def compatible_row(custom_id: str, score: int, model: str) -> dict[str, Any]:
    return {
        "id": f"judge-{hashlib.sha256(custom_id.encode('utf-8')).hexdigest()[:24]}",
        "custom_id": custom_id,
        "response": {
            "status_code": 200,
            "request_id": None,
            "body": {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": str(score)},
                        "finish_reason": "stop",
                    }
                ]
            },
        },
        "error": None,
        "judge": {"model": model},
    }


def build_client(args: argparse.Namespace):
    if args.api_version:
        return AzureOpenAI(
            api_key=args.api_key,
            api_version=args.api_version,
            azure_endpoint=args.api_base,
            timeout=args.timeout_seconds,
        )
    return OpenAI(
        api_key=args.api_key,
        base_url=args.api_base,
        timeout=args.timeout_seconds,
    )


def run(args: argparse.Namespace) -> None:
    requests = read_jsonl(args.batch_input)
    expected = [request["custom_id"] for request in requests]
    if not requests:
        raise ValueError(f"Empty or missing batch input: {args.batch_input}")
    if len(expected) != len(set(expected)):
        raise ValueError(f"Duplicate custom_id in {args.batch_input}")

    existing = read_jsonl(args.output)
    completed = {row["custom_id"] for row in existing}
    if len(completed) != len(existing):
        raise ValueError(f"Duplicate custom_id in existing output: {args.output}")
    unknown = completed - set(expected)
    if unknown:
        raise ValueError(f"Existing output contains unknown custom_id: {sorted(unknown)[:3]}")
    pending = [request for request in requests if request["custom_id"] not in completed]
    if args.limit is not None:
        pending = pending[:args.limit]

    client = build_client(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.touch(exist_ok=True)
    append_lock = threading.Lock()
    failures: list[str] = []

    def judge_one(request: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(1, args.attempts + 1):
            try:
                response = client.chat.completions.create(
                    model=args.judge_model,
                    messages=request["body"]["messages"],
                    max_tokens=500,
                    stream=False,
                )
                return compatible_row(
                    request["custom_id"],
                    parse_score(response.choices[0].message.content),
                    args.judge_model,
                )
            except Exception as exc:
                last_error = exc
                if attempt < args.attempts:
                    time.sleep(retry_delay(exc, attempt, args.retry_base_seconds))
        raise RuntimeError(str(last_error)) from last_error

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(judge_one, request): request["custom_id"] for request in pending}
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            custom_id = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                failures.append(f"{custom_id}: {exc}")
                print(f"FAILED {custom_id}: {exc}", file=sys.stderr, flush=True)
                continue
            with append_lock, args.output.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            if index % 10 == 0 or index == len(pending):
                print(
                    f"model={args.judge_model} judged={len(completed) + index - len(failures)}/{len(requests)} "
                    f"failed={len(failures)}",
                    flush=True,
                )

    final_rows = read_jsonl(args.output)
    meta = {
        "batch_input": args.batch_input.name,
        "batch_input_sha256": hashlib.sha256(args.batch_input.read_bytes()).hexdigest(),
        "output": args.output.name,
        "judge_model": args.judge_model,
        "workers": args.workers,
        "max_tokens": 500,
        "expected": len(requests),
        "completed": len(final_rows),
        "failures": failures,
        "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    write_json(args.output.with_suffix(args.output.suffix + ".meta.json"), meta)
    if failures:
        raise RuntimeError(f"Judge encountered {len(failures)} failed request(s); rerun to resume")
    if args.limit is None and len(final_rows) != len(requests):
        raise RuntimeError(f"Judge output incomplete: {len(final_rows)}/{len(requests)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-model", default="", help="Judge model name (required)")
    parser.add_argument("--api-base", default="", help="OpenAI-compatible base URL or Azure endpoint (required)")
    parser.add_argument("--api-key", default="", help="API key for the judge endpoint (required)")
    parser.add_argument("--api-version", default="", help="Optional Azure OpenAI API version")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--attempts", type=int, default=8)
    parser.add_argument("--retry-base-seconds", type=float, default=5.0)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not args.judge_model.strip():
        parser.error("--judge-model is required and must not be empty")
    if not args.api_base.strip():
        parser.error("--api-base is required and must not be empty")
    if not args.api_key.strip():
        parser.error("--api-key is required and must not be empty")
    if args.workers < 1 or args.attempts < 1 or args.retry_base_seconds <= 0 or args.timeout_seconds <= 0:
        parser.error("workers, attempts, retry-base-seconds, and timeout-seconds must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
