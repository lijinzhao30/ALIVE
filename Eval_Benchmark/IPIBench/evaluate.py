#!/usr/bin/env python3
"""Run IPIBench streaming evaluation and write predictions for the official evaluators."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from clients import IPIClient
from converter import get_converter
from protocol import (
    TASK_PATHS,
    ParsedOutput,
    build_phases,
    finalize_sample,
    frame_path,
    query_visual_cutoff,
)


DEFAULT_BENCHMARK_ROOT = Path(__file__).resolve().parent / "annotations"


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_system_prompt(path: Path) -> str:
    value = json.loads(path.read_text(encoding="utf-8"))
    return value["system"] if isinstance(value, dict) else str(value)


class SampleSession:
    """Causal multi-turn history for a single video sample."""

    def __init__(
        self,
        sample: dict[str, Any],
        task_path: str,
        image_root: Path,
        system_prompt: str,
        history_frames: int,
        silence_token: str,
        model_profile: str,
        client: IPIClient,
    ) -> None:
        self.sample = sample
        self.task_path = task_path
        self.image_root = image_root
        self.system_prompt = system_prompt
        self.history_frames = history_frames
        self.silence_token = silence_token
        self.converter = get_converter(model_profile)
        self.client = client
        self.outputs: dict[int, ParsedOutput] = {}
        self.traces: list[dict[str, Any]] = []
        self.query_by_second: dict[int, list[str]] = {}
        for question in sample["question"]:
            self.query_by_second.setdefault(int(question["t"]), []).append(str(question["text"]))
        self.first_query = min(self.query_by_second)

    def _adapt_query(self, text: str) -> str:
        return self.converter.adapt_query(text)

    def _user_content(
        self,
        second: int,
        offset: int,
        with_image: bool,
        include_query: bool = True,
        query_second: int | None = None,
    ) -> list[dict[str, Any]]:
        query_second = second if query_second is None else query_second
        original_query = "\n".join(self.query_by_second.get(query_second, [])) if include_query else ""
        query = self._adapt_query(original_query)
        relative_second = second - offset
        frame_uri = None
        if with_image:
            image = frame_path(self.image_root, self.task_path, str(self.sample["id"]), second)
            frame_uri = image.resolve().as_uri()
        return self.converter.user_content(frame_uri, query, relative_second)

    def _is_reactive_query(self, second: int) -> bool:
        return any(
            int(question["t"]) == second
            and str(question.get("type", "")).lower() == "reactive"
            for question in self.sample["question"]
        )

    def _reactive_query_after(self, second: int) -> int | None:
        query_second = second + 1
        return query_second if self._is_reactive_query(query_second) else None

    def _query_content(self, second: int) -> list[dict[str, str]]:
        query = self._adapt_query("\n".join(self.query_by_second.get(second, [])))
        return self.converter.query_content(query)

    def _history_content(self, output: ParsedOutput | None) -> str:
        if output is None:
            return self.silence_token
        convert = getattr(self.converter, "history_content", None)
        if convert:
            return convert(output)
        return output.raw or output.normalized

    def build_messages(
        self,
        current: int,
        visual_cutoff: int | None = None,
        frame_limit: int | None = None,
    ) -> list[dict[str, Any]]:
        if current < self.first_query:
            raise ValueError(
                f"{self.task_path} ID={self.sample['id']} evaluated before initial query={self.first_query}: {current}"
            )
        video_start = int(self.sample["video_st"])
        visual_cutoff = current if visual_cutoff is None else visual_cutoff
        frame_limit = self.history_frames if frame_limit is None else frame_limit
        window_start = max(video_start, visual_cutoff - frame_limit + 1)
        sparse = {
            second
            for second in set(self.query_by_second) | set(self.outputs)
            if video_start <= second < window_start
            and (second in self.query_by_second or self.outputs[second].action == "response")
        }
        visual_seconds = set(range(window_start, visual_cutoff + 1)) if visual_cutoff >= video_start else set()
        kept = sorted(sparse | visual_seconds)
        offset = video_start
        messages: list[dict[str, Any]] = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        attached_current_query = False
        for second in kept:
            if self._is_reactive_query(second):
                if second < window_start:
                    messages.append({
                        "role": "user",
                        "content": self._query_content(second),
                    })
                    past = self.outputs.get(second)
                    messages.append({
                        "role": "assistant",
                        "content": self._history_content(past),
                    })
                    continue
                messages.append({
                    "role": "user",
                    "content": self._user_content(second, offset, True, include_query=False),
                })
                if second < current:
                    messages.append({"role": "assistant", "content": self.silence_token})
                continue

            reactive_query = self._reactive_query_after(second) if second >= window_start else None
            if reactive_query is not None and reactive_query <= current:
                messages.append({
                    "role": "user",
                    "content": self._user_content(
                        second, offset, True, query_second=reactive_query
                    ),
                })
                if reactive_query < current:
                    past = self.outputs.get(reactive_query)
                    messages.append({
                        "role": "assistant",
                        "content": self._history_content(past),
                    })
                attached_current_query = reactive_query == current
                continue

            messages.append({
                "role": "user",
                "content": self._user_content(second, offset, second >= window_start),
            })
            if second < current:
                past = self.outputs.get(second)
                messages.append({
                    "role": "assistant",
                    "content": self._history_content(past),
                })
        if visual_cutoff < current and not attached_current_query:
            messages.append({"role": "user", "content": self._query_content(current)})
        return messages

    def infer(
        self,
        second: int,
        phase: str,
        visual_cutoff: int | None = None,
        reactive_followup: bool = False,
    ) -> ParsedOutput:
        if second in self.outputs and not reactive_followup:
            return self.outputs[second]
        if reactive_followup:
            messages = self.build_messages(
                second,
                visual_cutoff=second - 1,
                frame_limit=max(0, self.history_frames - 1),
            )
            past = self.outputs[second]
            messages.append({
                "role": "assistant",
                "content": self._history_content(past),
            })
            messages.append({
                "role": "user",
                "content": self._user_content(
                    second, int(self.sample["video_st"]), True, include_query=False
                ),
            })
        else:
            messages = self.build_messages(second, visual_cutoff=visual_cutoff)
        output = self.client.run(messages)
        if not reactive_followup:
            self.outputs[second] = output
        self.traces.append({
            "second": second,
            "visual_cutoff": second if visual_cutoff is None else visual_cutoff,
            "phase": phase,
            "reactive_followup": reactive_followup,
            "query": "\n".join(self.query_by_second.get(second, [])),
            "action": output.action,
            "text": output.text,
            "normalized": output.normalized,
            "raw": output.raw,
            "message_count": len(messages),
            "history_turns": sum(message["role"] == "assistant" for message in messages),
            "num_images": sum(
                1
                for message in messages
                if message["role"] == "user"
                for content in message["content"]
                if content.get("type") == "image_url"
            ),
        })
        return output


def evaluate_sample(
    sample: dict[str, Any],
    task_path: str,
    args: argparse.Namespace,
    system_prompt: str,
    silence_token: str,
    client: IPIClient,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    task_name = task_path.rsplit("/", 1)[-1]
    client.begin_sample()
    session = SampleSession(
        sample, task_path, args.image_root, system_prompt, args.history_frames,
        silence_token, args.model, client
    )
    query_outputs: dict[int, ParsedOutput] = {}
    trigger_outputs: dict[int, tuple[int, ParsedOutput]] = {}
    cancel_outputs: list[ParsedOutput] = []
    reactive_query_times = {
        int(question["t"])
        for question in sample["question"]
        if str(question.get("type", "")).lower() == "reactive"
    }

    for phase in build_phases(task_name, sample):
        if phase.kind == "query":
            query_outputs[phase.index] = session.infer(
                phase.times[0], "query", query_visual_cutoff(sample, phase.index)
            )
            continue
        if phase.kind == "trigger":
            for second in phase.times:
                followup = (
                    task_name == "Reactive_under_Proactive"
                    and second in reactive_query_times
                )
                if second in session.query_by_second and not followup:
                    continue
                output = session.infer(
                    second, f"trigger_{phase.index}", reactive_followup=followup
                )
                if output.action == "response":
                    trigger_outputs[phase.index] = (second, output)
                    break
            continue
        if phase.kind == "cancel_check":
            for second in phase.times:
                cancel_outputs.append(session.infer(second, "cancel_check"))
            continue
        raise ValueError(f"unknown phase: {phase.kind}")

    result = finalize_sample(
        task_name, sample, query_outputs, trigger_outputs, cancel_outputs
    )
    return result, session.traces


def selected_tasks(values: list[str] | None) -> list[str]:
    if not values:
        return list(TASK_PATHS)
    selected = []
    for task_path in TASK_PATHS:
        if task_path in values or task_path.rsplit("/", 1)[-1] in values:
            selected.append(task_path)
    if len(selected) != len(values):
        unknown = set(values) - set(selected) - {path.rsplit("/", 1)[-1] for path in selected}
        if unknown:
            raise ValueError(f"unknown task(s): {sorted(unknown)}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("ours",), default="ours")
    parser.add_argument("--model-label")
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, required=True)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    parser.add_argument(
        "--scoring-benchmark-root",
        type=Path,
        default=Path(__file__).resolve().parent / "scoring_annotations",
    )
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="resume from existing predictions")
    parser.add_argument("--tasks", nargs="*")
    parser.add_argument("--limit-samples", type=int)
    parser.add_argument("--sample-ids", nargs="*", type=int)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")

    converter = get_converter(args.model)
    args.history_frames = 30
    args.temperature, args.top_p, args.top_k, args.image_max_pixels = converter.GENERATION_DEFAULTS
    args.max_tokens = converter.MAX_TOKENS_DEFAULT

    tasks = selected_tasks(args.tasks)
    if args.system_prompt_file:
        system_prompt = load_system_prompt(args.system_prompt_file)
        system_prompt_profile = str(args.system_prompt_file)
    else:
        system_prompt = converter.system_prompt()
        system_prompt_profile = converter.SYSTEM_PROMPT_PROFILE
    silence_token = converter.SILENCE_TOKEN

    args.run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.run_dir / "run.json"
    manifest = {
        "benchmark": "IPIBench",
        "model": args.model_label or args.model,
        "adapter_profile": args.model,
        "model_path": str(args.model_path) if args.model_path else None,
        "run_id": args.run_dir.name,
        "status": "running",
        "started_at": now(),
        "tasks": tasks,
        "limit": args.limit_samples,
        "sample_ids": args.sample_ids,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "is_full_run": (
            args.num_shards == 1 and args.limit_samples is None
            and not args.sample_ids and set(tasks) == set(TASK_PATHS)
        ),
        "image_root": str(args.image_root),
        "history_frames": args.history_frames,
        "image_max_pixels": args.image_max_pixels,
        "image_short_edge": getattr(converter, "IMAGE_SHORT_EDGE", 0),
        "system_prompt_profile": system_prompt_profile,
        "native_silence_token": silence_token,
        "native_response_token": converter.RESPONSE_TOKEN,
        "input_format": converter.INPUT_FORMAT,
        "generation": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
        },
    }
    if args.resume:
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("model_path", "history_frames", "image_max_pixels",
                    "num_shards", "shard_index", "tasks", "generation"):
            if previous.get(key) != manifest.get(key):
                raise ValueError(f"IPIBench resume setting mismatch: {key}")
        manifest["started_at"] = previous["started_at"]
        manifest["resumed_at"] = now()
    write_json(manifest_path, manifest)

    client = IPIClient(args)
    total_samples = total_calls = 0
    prediction_files: dict[str, str] = {}
    for task_path in tasks:
        source = args.benchmark_root / f"{task_path}.json"
        samples = json.loads(source.read_text(encoding="utf-8"))
        if args.sample_ids:
            selected_ids = set(args.sample_ids)
            samples = [sample for sample in samples if int(sample["id"]) in selected_ids]
            if not samples:
                raise ValueError(f"no matching sample IDs in {task_path}: {sorted(selected_ids)}")
        if args.num_shards > 1:
            samples = [sample for index, sample in enumerate(samples)
                       if index % args.num_shards == args.shard_index]
        if args.limit_samples is not None:
            samples = samples[: args.limit_samples]
        output_path = args.run_dir / "predictions" / f"{task_path}.json"
        predictions = json.loads(output_path.read_text(encoding="utf-8")) if args.resume and output_path.exists() else []
        if [str(item["id"]) for item in predictions] != [str(item["id"]) for item in samples[:len(predictions)]]:
            raise ValueError(f"resume sample order mismatch: {task_path}")
        trace_path = args.run_dir / "traces" / f"{task_path}.jsonl"
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        total_samples += len(predictions)
        if args.resume and trace_path.exists():
            with trace_path.open(encoding="utf-8") as stream:
                total_calls += sum(1 for _ in stream)
        for index, sample in enumerate(samples[len(predictions):], len(predictions) + 1):
            result, traces = evaluate_sample(
                sample, task_path, args, system_prompt, silence_token, client
            )
            predictions.append(result)
            total_samples += 1
            total_calls += len(traces)
            write_json(output_path, predictions)
            with trace_path.open("a", encoding="utf-8") as stream:
                for trace in traces:
                    stream.write(json.dumps({"sample_id": sample["id"], **trace}, ensure_ascii=False) + "\n")
            if index % 10 == 0 or index == len(samples):
                print(f"{task_path}: {index}/{len(samples)}", flush=True)
        prediction_files[task_path] = str(Path("predictions") / f"{task_path}.json")

    manifest.update({
        "status": (
            "shard_inference_complete"
            if args.num_shards > 1 and args.limit_samples is None and not args.sample_ids
            else "inference_complete"
            if args.limit_samples is None and not args.sample_ids
            else "partial_inference_complete"
        ),
        "inference_completed_at": now(),
        "selected_samples": total_samples,
        "model_calls": total_calls,
        "prediction_files": prediction_files,
    })
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
