#!/usr/bin/env python3
"""Continuous causal 2 FPS ProactiveVideoQA evaluator for the WEB subset."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import evaluate as base_eval
from clients import IPIClient
from converter import get_converter
from media_2fps import TARGET_FPS, shared_frame_sequence_2fps


DATASETS = base_eval.DATASETS
MAX_HISTORY_FRAMES = base_eval.MAX_HISTORY_FRAMES
RETAIN_FRAMES = base_eval.WEB_RETAIN_FRAMES
PREFIX = base_eval.OURS_CONTINUOUS_MONITORING_PREFIX


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _round_time(round_index: int) -> float:
    return round(round_index / TARGET_FPS, 6)


def _query_rounds(sample: dict[str, Any]) -> dict[int, list[str]]:
    """Assign user turns to the first causal 2 FPS observation tick."""
    rounds: dict[int, list[str]] = defaultdict(list)
    for turn in sample["conversation"]:
        if turn["role"] == "user":
            round_index = max(0, math.ceil(float(turn["time"]) * TARGET_FPS - 1e-9))
            rounds[round_index].append(str(turn["content"]))
    return dict(rounds)


def _first_visual_round(current: int, history_frames: int, retain_frames: int) -> int:
    return base_eval.first_visual_tick(
        current, history_frames, "web_chunk_retain", retain_frames,
    )


def _build_messages(
    frames: list[Path],
    current: int,
    turns: dict[int, list[str]],
    outputs: dict[int, Any],
    converter: Any,
    history_frames: int,
    retain_frames: int,
) -> list[dict[str, Any]]:
    if turns and current < min(turns):
        raise ValueError("cannot evaluate before initial user question arrives")
    first_visual = _first_visual_round(current, history_frames, retain_frames)
    messages: list[dict[str, Any]] = []
    system = converter.system_prompt()
    if system:
        messages.append({"role": "system", "content": system})
    for round_index in range(current + 1):
        query = converter.adapt_query("\n".join(turns.get(round_index, [])))
        past_reply = outputs.get(round_index)
        if round_index < first_visual and not query and (
            past_reply is None or past_reply.action != "response"
        ):
            continue
        image = frames[round_index].resolve().as_uri() if round_index >= first_visual else None
        messages.append({
            "role": "user",
            "content": converter.user_content(image, query, _round_time(round_index)),
        })
        if round_index < current:
            messages.append({
                "role": "assistant",
                "content": base_eval.history_text(converter, past_reply),
            })
    return messages


def evaluate_sample(
    sample: dict[str, Any], dataset: str, args: argparse.Namespace, converter: Any, client: IPIClient,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    sample = base_eval.prefix_initial_proactive_question(sample, PREFIX)
    video = args.video_root / dataset / "videos" / sample["video"]
    turns = _query_rounds(sample)
    if not turns:
        raise ValueError(f"no user question found: {sample['question_id']}")
    outputs: dict[int, Any] = {}
    responses: list[dict[str, Any]] = []
    traces: list[dict[str, Any]] = []
    client.begin_sample()
    sequence = shared_frame_sequence_2fps(
        video, args.frame_cache_root, float(sample["duration"]), str(args.ffmpeg_bin),
    )
    frames = list(sequence.paths)
    for round_index in range(len(frames)):
        messages = _build_messages(
            frames, round_index, turns, outputs, converter,
            args.history_frames, args.retain_frames,
        )
        output = client.run(messages)
        outputs[round_index] = output
        observed_time = _round_time(round_index)
        if output.action == "response":
            responses.append({"time": observed_time, "content": output.text})
        first_visual = _first_visual_round(
            round_index, args.history_frames, args.retain_frames,
        )
        traces.append({
            "question_id": sample["question_id"],
            "video": sample["video"],
            "round_index": round_index,
            "time": observed_time,
            "query": turns.get(round_index, []),
            "visible_frame_indices": list(range(first_visual, round_index + 1)),
            "visible_frame_times": [_round_time(item) for item in range(first_visual, round_index + 1)],
            "frame_cache_key": sequence.cache_key,
            "action": output.action,
            "raw": output.raw,
            "normalized": output.normalized,
            "response_text": output.text,
        })
    return {"question_id": sample["question_id"], "model_response_list": responses}, traces


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("ours",))
    parser.add_argument("--model-label")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["WEB"])
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--history-frames", type=int, default=MAX_HISTORY_FRAMES)
    parser.add_argument("--retain-frames", type=int, default=RETAIN_FRAMES)
    parser.add_argument("--frame-cache-root", type=Path, required=True)
    parser.add_argument("--ffmpeg-bin", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--repetition-penalty", type=float)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--image-max-pixels", type=int, default=786432)
    parser.add_argument("--image-short-edge", type=int, default=480)
    args = parser.parse_args()
    if not args.data_root.is_dir() or not args.video_root.is_dir():
        parser.error("annotation root or video root is missing")
    if not 1 <= args.history_frames <= MAX_HISTORY_FRAMES:
        parser.error(f"history-frames must be in [1, {MAX_HISTORY_FRAMES}]")
    if not 0 <= args.retain_frames < args.history_frames:
        parser.error("retain-frames must satisfy 0 <= retain < history")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("invalid shard arguments")
    _, generation = base_eval.load_checkpoint_generation_config(args.model_path)
    converter = get_converter("ours")
    defaults = converter.GENERATION_DEFAULTS
    args.max_tokens = converter.MAX_TOKENS_DEFAULT if args.max_tokens is None else args.max_tokens
    args.temperature = float(generation.get("temperature", defaults[0])) if args.temperature is None else args.temperature
    args.top_p = float(generation.get("top_p", defaults[1])) if args.top_p is None else args.top_p
    args.top_k = int(generation.get("top_k", defaults[2])) if args.top_k is None else args.top_k
    args.repetition_penalty = float(generation.get("repetition_penalty", 1.0)) if args.repetition_penalty is None else args.repetition_penalty
    args.presence_penalty = float(generation.get("presence_penalty", 0.0)) if args.presence_penalty is None else args.presence_penalty
    return args


def main() -> None:
    args = _arguments()
    converter = get_converter("ours")
    configure_short_edge = getattr(converter, "configure_image_short_edge", None)
    if configure_short_edge:
        configure_short_edge(args.image_short_edge)
    config = {
        "benchmark": "ProactiveVideoQA",
        "protocol_profile": "ours_continuous_mixed_web_2fps",
        "model": "ours",
        "model_label": args.model_label or "ours",
        "model_path": str(args.model_path),
        "datasets": args.datasets,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "limit_samples": args.limit_samples,
        "dry_run": False,
        "history_frames": args.history_frames,
        "history_policy": "web_chunk_retain",
        "retain_frames": args.retain_frames,
        "target_fps": TARGET_FPS,
        "auto_confirm_monitoring": False,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": args.repetition_penalty,
        "presence_penalty": args.presence_penalty,
        "frame_sampling": "explicit_at_or_before_tick_2fps_source_indices",
        "image_max_pixels": args.image_max_pixels,
        "image_short_edge": args.image_short_edge,
        "input_format": converter.INPUT_FORMAT,
    }
    manifest_path = args.run_dir / "run.json"
    if args.resume:
        prior = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prior["config"] != config:
            raise ValueError("resume configuration does not match existing run.json")
    elif args.run_dir.exists() and any((args.run_dir / name).exists() for name in ("run.json", "predictions", "traces")):
        raise FileExistsError(f"run directory already exists (pass --resume to continue): {args.run_dir}")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    _write_json(manifest_path, {"status": "running", "started_at": datetime.now().astimezone().isoformat(), "config": config})
    client = IPIClient(args)
    for dataset in args.datasets:
        samples = json.loads((args.data_root / dataset / "anno.json").read_text(encoding="utf-8"))[args.shard_index::args.num_shards]
        if args.limit_samples is not None:
            samples = samples[:args.limit_samples]
        prediction = args.run_dir / "predictions" / f"{dataset}.jsonl"
        prediction.parent.mkdir(parents=True, exist_ok=True)
        completed = base_eval.load_completed(prediction, samples) if args.resume else 0
        for local_index, sample in enumerate(samples[completed:], completed):
            result, traces = evaluate_sample(sample, dataset, args, converter, client)
            trace_path = args.run_dir / "traces" / dataset / f"{local_index:05d}.jsonl"
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            trace_path.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in traces), encoding="utf-8")
            with prediction.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            if (local_index + 1) % 10 == 0 or local_index + 1 == len(samples):
                print(f"{dataset} shard={args.shard_index}: {local_index + 1}/{len(samples)}", flush=True)
    _write_json(manifest_path, {"status": "inference_complete", "completed_at": datetime.now().astimezone().isoformat(), "config": config})


if __name__ == "__main__":
    main()
