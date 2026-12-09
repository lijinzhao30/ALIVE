#!/usr/bin/env python3
"""Continuous 1 FPS ProactiveVideoQA evaluator for ALIVE."""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from clients import IPIClient
from common.local_chat import ParsedOutput
from converter import get_converter
from media import shared_frame_sequence


DATASETS = ("WEB", "EGO", "TV", "VAD")
MAX_HISTORY_FRAMES = 30
WEB_RETAIN_FRAMES = 10
OURS_CONTINUOUS_MONITORING_PREFIX = (
    "Continue observing the video and answer the following question whenever "
    "you have enough information."
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_checkpoint_generation_config(model_path: Path | None) -> tuple[Path | None, dict[str, Any]]:
    """Load optional generation defaults from the checkpoint directory if present."""
    if model_path is None:
        return None, {}
    path = model_path / "generation_config.json"
    if not path.is_file():
        return None, {}
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"generation_config.json must be a JSON object: {path}")
    return path, value


def query_turns(sample: dict[str, Any]) -> dict[int, list[str]]:
    """Assign user turns and subtitles to the next causal 1 FPS observation tick."""
    turns: dict[int, list[str]] = defaultdict(list)
    for turn in sample["conversation"]:
        if turn["role"] == "user":
            tick = max(0, math.ceil(float(turn["time"]) - 1e-9))
            turns[tick].append(str(turn["content"]))
    return dict(turns)


def prefix_initial_proactive_question(
    sample: dict[str, Any], prefix: str,
) -> dict[str, Any]:
    """Prefix only the first user question while keeping later subtitles unchanged."""
    result = copy.deepcopy(sample)
    for turn in result.get("conversation", []):
        if turn.get("role") != "user":
            continue
        content = str(turn.get("content", "")).strip()
        if not content:
            raise ValueError(f"initial user question is empty: {sample.get('question_id')}")
        turn["content"] = f"{prefix} {content}"
        return result
    raise ValueError(f"no user question found: {sample.get('question_id')}")


def history_text(converter: Any, output: ParsedOutput | None) -> str:
    if output is None:
        return converter.SILENCE_TOKEN
    native = getattr(converter, "history_content", None)
    return native(output) if native else output.raw or output.normalized


def first_visual_tick(
    current: int,
    history_frames: int,
    history_policy: str = "web_chunk_retain",
    retain_frames: int = WEB_RETAIN_FRAMES,
) -> int:
    """Return the first visual tick visible to the current request."""
    if history_policy == "sliding":
        return max(0, current - history_frames + 1)
    if history_policy != "web_chunk_retain":
        raise ValueError(f"unknown visual history policy: {history_policy}")
    if not 0 <= retain_frames < history_frames:
        raise ValueError("web_chunk_retain requires 0 <= retain_frames < history_frames")
    if current < history_frames:
        return 0
    stride = history_frames - retain_frames
    return stride * ((current - retain_frames) // stride)


def build_messages(
    frames: list[Path],
    current: int,
    turns: dict[int, list[str]],
    outputs: dict[int, ParsedOutput],
    converter: Any,
    history_frames: int,
    history_policy: str = "web_chunk_retain",
    retain_frames: int = WEB_RETAIN_FRAMES,
) -> list[dict[str, Any]]:
    if turns and current < min(turns):
        raise ValueError("cannot evaluate before initial user question arrives")
    first_visual = first_visual_tick(
        current, history_frames, history_policy, retain_frames,
    )
    system = converter.system_prompt()
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    for tick in range(current + 1):
        question = converter.adapt_query("\n".join(turns.get(tick, [])))
        past_reply = outputs.get(tick)
        if tick < first_visual and not question and (
            past_reply is None or past_reply.action != "response"
        ):
            continue
        image = frames[tick].resolve().as_uri() if tick >= first_visual else None
        messages.append({
            "role": "user",
            "content": converter.user_content(image, question, tick),
        })
        if tick < current:
            messages.append({
                "role": "assistant",
                "content": history_text(converter, past_reply),
            })
    return messages


def evaluate_sample(
    sample: dict[str, Any],
    dataset: str,
    args: argparse.Namespace,
    converter: Any,
    client: IPIClient | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prefixed = prefix_initial_proactive_question(sample, OURS_CONTINUOUS_MONITORING_PREFIX)
    video = args.video_root / dataset / "videos" / prefixed["video"]
    stop_time = float(prefixed["duration"])
    turns = query_turns(prefixed)
    if not turns:
        raise ValueError(f"no user question found: {prefixed['question_id']}")
    outputs: dict[int, ParsedOutput] = {}
    responses: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    if client:
        client.begin_sample()
    frame_sequence = shared_frame_sequence(
        video, args.frame_cache_root, stop_time, str(args.ffmpeg_bin)
    )
    frames = list(frame_sequence.paths)
    last_tick = min(len(frames) - 1, math.floor(stop_time))
    for tick in range(min(turns), last_tick + 1):
        messages = build_messages(
            frames, tick, turns, outputs, converter, args.history_frames,
            "web_chunk_retain", args.retain_frames,
        )
        output = (
            converter.parse_model_output(converter.SILENCE_TOKEN)
            if client is None else client.run(messages)
        )
        outputs[tick] = output
        if output.action == "response":
            responses.append({"time": tick, "content": output.text})
        first_visual = first_visual_tick(
            tick, args.history_frames, "web_chunk_retain", args.retain_frames,
        )
        traces.append({
            "question_id": prefixed["question_id"],
            "video": prefixed["video"],
            "time": tick,
            "query": turns.get(tick, []),
            "visible_frame_indices": list(range(first_visual, tick + 1)),
            "frame_cache_key": frame_sequence.cache_key,
            "action": output.action,
            "raw": output.raw,
            "normalized": output.normalized,
            "response_text": output.text,
        })
    return {
        "question_id": prefixed["question_id"],
        "model_response_list": responses,
    }, traces


def load_completed(path: Path, expected: list[dict[str, Any]]) -> int:
    if not path.is_file():
        return 0
    with path.open(encoding="utf-8") as stream:
        completed = [json.loads(line)["question_id"] for line in stream if line.strip()]
    expected_ids = [item["question_id"] for item in expected[:len(completed)]]
    if completed != expected_ids:
        raise ValueError(f"resume sample order mismatch: {path}")
    return len(completed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ours",), default="ours")
    parser.add_argument("--model-label")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, required=True)
    parser.add_argument("--data-root", type=Path, default=HERE / "annotations")
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["EGO", "TV", "VAD"])
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--history-frames", type=int, default=MAX_HISTORY_FRAMES)
    parser.add_argument("--protocol-profile", choices=("ours_continuous",), default="ours_continuous")
    parser.add_argument("--retain-frames", type=int, default=WEB_RETAIN_FRAMES)
    parser.add_argument("--frame-cache-root", type=Path, required=True)
    parser.add_argument("--ffmpeg-bin", type=Path, default=Path(shutil.which("ffmpeg") or "ffmpeg"))
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--image-max-pixels", type=int, default=786432)
    parser.add_argument("--image-short-edge", type=int, default=480)
    parser.add_argument("--question-id", action="append")
    args = parser.parse_args()

    if not args.data_root.is_dir() or not args.video_root.is_dir():
        parser.error("annotation root or video root is missing")
    if not 1 <= args.history_frames <= MAX_HISTORY_FRAMES:
        parser.error(f"history-frames must be in [1, {MAX_HISTORY_FRAMES}]")
    if not 0 <= args.retain_frames < args.history_frames:
        parser.error("retain-frames must satisfy 0 <= retain-frames < history-frames")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("invalid shard arguments")
    if args.limit_samples is not None and args.limit_samples < 1:
        parser.error("limit-samples must be positive")

    converter = get_converter(args.model)
    _, checkpoint_generation = load_checkpoint_generation_config(args.model_path)
    defaults = converter.GENERATION_DEFAULTS
    args.max_tokens = converter.MAX_TOKENS_DEFAULT if args.max_tokens is None else args.max_tokens
    args.temperature = float(checkpoint_generation.get("temperature", defaults[0])) if args.temperature is None else args.temperature
    args.top_p = float(checkpoint_generation.get("top_p", defaults[1])) if args.top_p is None else args.top_p
    args.top_k = int(checkpoint_generation.get("top_k", defaults[2])) if args.top_k is None else args.top_k
    args.repetition_penalty = float(checkpoint_generation.get("repetition_penalty", 1.0)) if args.repetition_penalty is None else args.repetition_penalty
    args.presence_penalty = float(checkpoint_generation.get("presence_penalty", 0.0)) if args.presence_penalty is None else args.presence_penalty

    configure_short_edge = getattr(converter, "configure_image_short_edge", None)
    if configure_short_edge is not None:
        configure_short_edge(args.image_short_edge)

    config = {
        "benchmark": "ProactiveVideoQA",
        "protocol_profile": "ours_continuous_mixed_rest_1fps",
        "model": args.model,
        "model_label": args.model_label or args.model,
        "model_path": str(args.model_path),
        "datasets": args.datasets,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "limit_samples": args.limit_samples,
        "dry_run": args.dry_run,
        "history_frames": args.history_frames,
        "history_policy": "web_chunk_retain",
        "retain_frames": args.retain_frames,
        "auto_confirm_monitoring": False,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
        "frame_sampling": "explicit_round_near_1fps_source_indices",
        "image_max_pixels": args.image_max_pixels,
        "image_short_edge": args.image_short_edge,
        "input_format": converter.INPUT_FORMAT,
    }

    manifest_path = args.run_dir / "run.json"
    if args.resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous["config"] != config:
            raise ValueError("resume configuration does not match existing run.json")
    elif args.run_dir.exists() and any(
        (args.run_dir / name).exists() for name in ("run.json", "predictions", "traces")
    ):
        raise FileExistsError(f"run directory already exists (pass --resume to continue): {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(manifest_path, {
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(),
        "config": config,
    })

    client: IPIClient | None = None if args.dry_run else IPIClient(args)
    requested_question_ids = set(args.question_id or [])
    for dataset in args.datasets:
        source = args.data_root / dataset / "anno.json"
        samples = json.loads(source.read_text(encoding="utf-8"))
        if requested_question_ids:
            samples = [s for s in samples if s["question_id"] in requested_question_ids]
        samples = samples[args.shard_index::args.num_shards]
        if args.limit_samples is not None:
            samples = samples[:args.limit_samples]
        prediction = args.run_dir / "predictions" / f"{dataset}.jsonl"
        prediction.parent.mkdir(parents=True, exist_ok=True)
        completed = load_completed(prediction, samples) if args.resume else 0
        for index, sample in enumerate(samples[completed:], completed):
            result, traces = evaluate_sample(sample, dataset, args, converter, client)
            trace_path = args.run_dir / "traces" / dataset / f"{index:05d}.jsonl"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text(
                "".join(json.dumps(trace, ensure_ascii=False) + "\n" for trace in traces),
                encoding="utf-8",
            )
            with prediction.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if (index + 1) % 10 == 0 or index + 1 == len(samples):
                print(f"{dataset}: {index + 1}/{len(samples)}", flush=True)

    write_json(manifest_path, {
        "status": "dry_run_complete" if args.dry_run else "inference_complete",
        "completed_at": datetime.now().astimezone().isoformat(),
        "config": config,
    })


if __name__ == "__main__":
    main()
