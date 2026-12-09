#!/usr/bin/env python3
"""Run StreamingBench evaluation and write predictions compatible with official count.py."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frame_sampling import check_ffmpeg, sample_frame_window
from native_adapter import (
    COMMON_IMAGE_MAX_PIXELS,
    INPUT_FORMAT,
    MAX_TOKENS,
    OUTPUT_FORMAT,
    ROOT,
    SETTING,
    NativeAdapter,
)


DEFAULT_DATA = ROOT / "annotations"
CONTEXT_SECONDS = -1
FRAME_MODE = "recent30"
FRAME_SHORT_EDGE = 448
TASKS = ("real", "omni", "sqa", "proactive")

TIMESTAMP_CORRECTIONS = {
    "00:12450": "00:12:45",
    "00:21:00": "00:00:21",
    "05:11:00": "00:05:11",
}
DATA_EXCLUSIONS = (
    {
        "task": "real", "video": "sample_332_real.mp4", "time_stamp": "0:05:29",
        "reason": "official MP4 is undecodable at this timestamp",
    },
    {
        "task": "real", "video": "sample_332_real.mp4", "time_stamp": "0:08:20",
        "reason": "official MP4 is undecodable at this timestamp",
    },
    {
        "task": "omni", "video": "sample_41_Scene_Understanding_26-50.mp4",
        "time_stamp": "00:06:22",
        "reason": "official timestamp exceeds the 316.674-second source video",
    },
)

MCQ_PROMPT_TEMPLATE = '''You are an advanced video question-answering AI assistant. You have been provided with some frames from the video and a multiple-choice question related to the video. Your task is to carefully analyze the video and provide the best answer to question, choosing from the four options provided. Respond with only the letter (A, B, C, or D) of the correct option.

Question: {}

Options:
{}
{}
{}
{}'''
OPEN_PROMPT_TEMPLATE = (
    "You are an advanced video question-answering AI assistant. You have been provided with a video and a "
    "question related to the video. Your task is to carefully analyze the video and provide the answer to the question. "
    "\n\nQuestion: {}\n"
)
SQA_PROMPT_TEMPLATE = '''You are an advanced video question-answering AI assistant. You have been provided with a video and a multiple-choice question related to the video. Your task is to carefully analyze the video and the provided context to answer the question, choosing from the four options provided. Respond with only the letter (A, B, C, or D) of the correct option.

{}

Here is the question. Answer it and don't confuse it with the previous conversation.
Question: {}

Options:
{}
{}
{}
{}

The best option is:'''
PROACTIVE_PROMPT_TEMPLATE = '''You are an advanced image question-answering AI assistant. You have been provided with images and a question related to the images. Your task is to carefully analyze the images and provide the answer to the question. You need to carefully confirm whether the images content meet the conditions of the question, and then output the correct content.

Question: {}

The answer is:
'''


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def append_jsonl(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def seconds(timestamp: str) -> int:
    timestamp = TIMESTAMP_CORRECTIONS.get(timestamp, timestamp)
    return sum(int(value) * 60**index for index, value in enumerate(reversed(timestamp.split(":"))))


def exclusion_for(task: str, video: Path, question: dict[str, Any]) -> dict[str, Any] | None:
    for exclusion in DATA_EXCLUSIONS:
        if (exclusion["task"] == task and exclusion["video"] == video.name
                and exclusion["time_stamp"] == question.get("time_stamp")):
            return exclusion
    return None


def choice(text: str) -> str:
    """Extract the leading option character as expected by official count.py."""
    cleaned = text.replace("</response>", "").replace("</silence>", "").strip()
    return cleaned[:1].upper()


def labeled_options(options: list[str]) -> list[str]:
    if len(options) < 4:
        raise ValueError(f"StreamingBench MCQ has fewer than 4 options: {options!r}")
    selected = options[:4]
    if selected[0].startswith("A."):
        return selected
    return [f"{label}. {option}" for label, option in zip("ABCD", selected)]


def build_regular_prompt(question: dict[str, Any]) -> str:
    if "options" in question:
        options = labeled_options(question["options"])
        return MCQ_PROMPT_TEMPLATE.format(question["question"], *options) + "\n\nThe best option is:"
    return OPEN_PROMPT_TEMPLATE.format(question["question"]) + "\n\nAnswer:"


def build_sqa_prompt(question: dict[str, Any], history: str) -> str:
    options = labeled_options(question["options"])
    return SQA_PROMPT_TEMPLATE.format(history, question["question"], *options)


def build_proactive_prompt(question: str) -> str:
    return PROACTIVE_PROMPT_TEMPLATE.format(question)


def relocate_video_paths(value: Any, video_root: Path) -> None:
    """Resolve annotation video filenames relative to ``video_root``."""
    if isinstance(value, dict):
        if "video_path" in value:
            source = Path(value["video_path"])
            if not source.is_file():
                value["video_path"] = str(video_root / source.name)
        for child in value.values():
            relocate_video_paths(child, video_root)
    elif isinstance(value, list):
        for child in value:
            relocate_video_paths(child, video_root)


class StreamingRunner:
    def __init__(self, adapter: Any, frame_cache_root: Path, audit_path: Path) -> None:
        self.adapter = adapter
        self.frame_mode = FRAME_MODE
        self.frame_cache_root = frame_cache_root
        self.short_edge = FRAME_SHORT_EDGE
        self.audit_path = audit_path
        self.exclusion_path = audit_path.with_name("data_exclusions.jsonl")
        self.audit_lock = threading.Lock()

    def record_exclusion(self, exclusion: dict[str, Any], question: dict[str, Any]) -> None:
        append_jsonl(self.exclusion_path, {
            **exclusion, "question": question["question"],
        })

    def run(self, video: Path, start: int, end: int, prompt: str,
            call: dict[str, Any]) -> str:
        window = sample_frame_window(
            video, start, end, self.frame_mode, self.frame_cache_root, self.short_edge,
        )
        answer = self.adapter.run_frames(window, prompt)
        trace = copy.deepcopy(getattr(self.adapter, "last_trace", None))
        if not trace or trace.get("image_count") != len(window.paths) or trace.get("scorable_output") != answer:
            raise ValueError("StreamingBench response audit mismatch across concurrent requests")
        audit = {
            **call,
            "source_video": video.name,
            "visible_start": start,
            "visible_end": end,
            "effective_visible_start": window.start,
            "effective_visible_end": window.end,
            "source_duration": window.source_duration,
            "window_clamped_to_source": (
                window.requested_start != window.start or window.requested_end != window.end
            ),
            "frame_mode": self.frame_mode,
            "frame_count": len(window.paths),
            "frame_cache_key": window.cache_key,
            "adapter_trace": trace,
        }
        with self.audit_lock:
            append_jsonl(self.audit_path, audit)
        return answer


def answer_question(runner: StreamingRunner, video: Path, question: dict[str, Any],
                    context_seconds: int, task: str, history: str = "") -> str:
    end = seconds(question["time_stamp"])
    start = max(0, end - context_seconds) if context_seconds > 0 else 0
    prompt = build_sqa_prompt(question, history) if task == "sqa" else build_regular_prompt(question)
    return runner.run(video, start, end, prompt, {
        "task": task, "question": question["question"], "call_type": "answer",
    })


def evaluate_regular(runner: StreamingRunner, data: list[dict[str, Any]], context_seconds: int,
                     model_name: str, task: str, checkpoint=None,
                     workers: int = 1) -> list[dict[str, Any]]:
    output = copy.deepcopy(data)
    if workers > 1:
        remaining = [0] * len(output)
        futures = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            for subset_index, subset in enumerate(output):
                video = Path(subset["video_path"])
                for question in subset["questions"]:
                    if model_name in question:
                        continue
                    exclusion = exclusion_for(task, video, question)
                    if exclusion:
                        question[model_name] = [""]
                        runner.record_exclusion(exclusion, question)
                        continue
                    remaining[subset_index] += 1
                    future = executor.submit(
                        answer_question, runner, video, question, context_seconds, task,
                    )
                    futures[future] = (subset_index, question)
            for future in concurrent.futures.as_completed(futures):
                subset_index, question = futures[future]
                raw = future.result()
                question[model_name] = [choice(raw)] if "options" in question else [raw]
                remaining[subset_index] -= 1
                if checkpoint and remaining[subset_index] == 0:
                    checkpoint(output)
        if checkpoint and not futures:
            checkpoint(output)
        return output

    for subset in output:
        video = Path(subset["video_path"])
        for question in subset["questions"]:
            if model_name in question:
                continue
            exclusion = exclusion_for(task, video, question)
            if exclusion:
                question[model_name] = [""]
                runner.record_exclusion(exclusion, question)
                continue
            raw = answer_question(runner, video, question, context_seconds, task)
            question[model_name] = [choice(raw)] if "options" in question else [raw]
        if checkpoint:
            checkpoint(output)
    return output


def evaluate_sqa(runner: StreamingRunner, data: list[list[dict[str, Any]]], context_seconds: int,
                 model_name: str, checkpoint=None,
                 workers: int = 1) -> list[list[dict[str, Any]]]:
    output = copy.deepcopy(data)

    def evaluate_sequence(sequence: list[dict[str, Any]]) -> list[dict[str, Any]]:
        history = ""
        for subset in sequence:
            video = Path(subset["video_path"])
            for question in subset["questions"]:
                if model_name not in question:
                    raw = answer_question(runner, video, question, context_seconds, "sqa", history)
                    question[model_name] = [choice(raw)]
                options = labeled_options(question["options"])
                if not history:
                    history = (
                        "Here are the contextual information related to the video. "
                        "Please answer the questions based on the contextual information: "
                    )
                history += (
                    f"At timestamp {question['time_stamp']}, the following question and answer occurred: "
                    f"Question: {question['question']}; Options: {options[0]}, {options[1]}, "
                    f"{options[2]}, {options[3]}; Answer: {question['answer']}; "
                )
        return sequence

    if workers > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(evaluate_sequence, copy.deepcopy(sequence)): sequence_index
                for sequence_index, sequence in enumerate(output)
            }
            for future in concurrent.futures.as_completed(futures):
                output[futures[future]] = future.result()
                if checkpoint:
                    checkpoint(output)
        return output

    for sequence in output:
        evaluate_sequence(sequence)
        if checkpoint:
            checkpoint(output)
    return output


def evaluate_proactive(runner: StreamingRunner, data: list[dict[str, Any]],
                       model_name: str, checkpoint=None,
                       workers: int = 1) -> list[dict[str, Any]]:
    output = copy.deepcopy(data)

    def answer_proactive_question(video: Path, question: dict[str, Any]) -> dict[str, Any]:
        start = seconds(question["time_stamp"])
        stop = seconds(question["ground_truth_time_stamp"]) + 4
        history = []
        answered: int | bool = False
        for current in range(start + 1, stop + 1):
            check = (
                f"{question['question']} Is it the right time to output "
                f"\"{question['ground_truth_output']}\"? You can only answer yes or no."
            )
            started = time.time()
            response = runner.run(
                video, start, current, build_proactive_prompt(check),
                {"task": "proactive", "question": question["question"],
                 "call_type": "timing_check", "current_time": current},
            )
            cost = time.time() - started
            history.extend([
                {"role": "user", "content": check, "time": current, "cost": cost},
                {"role": "assistant", "content": response, "time": current, "cost": cost},
            ])
            if "yes" in response.lower():
                started = time.time()
                response = runner.run(
                    video, start, current, build_proactive_prompt(question["question"]),
                    {"task": "proactive", "question": question["question"],
                     "call_type": "final_answer", "current_time": current},
                )
                cost = time.time() - started
                history.extend([
                    {"role": "user", "content": question["question"], "time": current, "cost": cost},
                    {"role": "assistant", "content": response, "time": current, "cost": cost},
                ])
                answered = current
                break
        return {"answered": answered, "dialog_history": history}

    if workers > 1:
        remaining = [0] * len(output)
        futures = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            for subset_index, subset in enumerate(output):
                video = Path(subset["video_path"])
                for question in subset["questions"]:
                    if model_name in question:
                        continue
                    remaining[subset_index] += 1
                    future = executor.submit(answer_proactive_question, video, question)
                    futures[future] = (subset_index, question)
            for future in concurrent.futures.as_completed(futures):
                subset_index, question = futures[future]
                question[model_name] = future.result()
                remaining[subset_index] -= 1
                if checkpoint and remaining[subset_index] == 0:
                    checkpoint(output)
        if checkpoint and not futures:
            checkpoint(output)
        return output

    for subset in output:
        video = Path(subset["video_path"])
        for question in subset["questions"]:
            if model_name in question:
                continue
            question[model_name] = answer_proactive_question(video, question)
        if checkpoint:
            checkpoint(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--frame-cache-root", type=Path, required=True)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--limit", type=int, help="run the first N videos per task")
    parser.add_argument("--resume", action="store_true", help="resume from existing partial predictions")
    parser.add_argument("--workers", type=int, default=1, help="number of concurrent request workers")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    model = "ours"
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = run_dir / "run.json"
    manifest = {
        "benchmark": "StreamingBench",
        "model": model,
        "adapter_profile": model,
        "model_path": str(args.model_path),
        "setting": SETTING,
        "run_id": run_dir.name,
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "tasks": args.tasks,
        "limit": args.limit,
        "context_seconds": CONTEXT_SECONDS,
        "is_full_run": args.limit is None and set(args.tasks) == set(TASKS),
        "data_root": str(args.data_root),
        "video_root": str(args.video_root),
        "timestamp_corrections": TIMESTAMP_CORRECTIONS,
        "data_exclusions": list(DATA_EXCLUSIONS),
        "frame_mode": FRAME_MODE,
        "frame_count": 30,
        "frame_short_edge": FRAME_SHORT_EDGE,
        "frame_cache_root": str(args.frame_cache_root),
        "frame_selection": "last up to 30 seconds at 1 FPS; no future frames and no padding",
        "ffmpeg": check_ffmpeg(),
        "decoding": {"max_tokens": MAX_TOKENS, "temperature": 0, "top_p": 1},
        "native_input_format": INPUT_FORMAT,
        "native_output_format": OUTPUT_FORMAT,
        "common_image_max_pixels_floor": COMMON_IMAGE_MAX_PIXELS,
        "workers": args.workers,
    }
    if manifest_path.exists():
        if not args.resume:
            raise FileExistsError(f"run.json already exists in {run_dir}; pass --resume to continue")
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ("model_path", "tasks", "limit"):
            if previous.get(key) != manifest.get(key):
                raise ValueError(f"StreamingBench resume setting mismatch: {key}")
        manifest["started_at"] = previous["started_at"]
        manifest["resumed_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    elif args.resume:
        raise FileNotFoundError(f"cannot --resume without existing manifest: {manifest_path}")
    write_json(manifest_path, manifest)
    adapter = NativeAdapter(args.server_host, args.server_port)
    runner = StreamingRunner(adapter, args.frame_cache_root, run_dir / "frame_audit.jsonl")
    task_files = {}
    for task in args.tasks:
        source = args.data_root / "questions" / f"questions_{task}.json"
        output = run_dir / f"predictions_{task}.json"
        if args.resume and output.exists():
            data = json.loads(output.read_text(encoding="utf-8"))
        else:
            data = json.loads(source.read_text(encoding="utf-8"))
            relocate_video_paths(data, args.video_root)
            if args.limit is not None:
                data = data[:args.limit]
        checkpoint = lambda value, target=output: write_json(target, value)
        if task == "sqa":
            result = evaluate_sqa(runner, data, CONTEXT_SECONDS, model, checkpoint, args.workers)
        elif task == "proactive":
            result = evaluate_proactive(runner, data, model, checkpoint, args.workers)
        else:
            result = evaluate_regular(
                runner, data, CONTEXT_SECONDS, model, task, checkpoint, args.workers,
            )
        write_json(output, result)
        task_files[task] = output.name
        print(output)
    manifest.update({
        "status": "inference_complete",
        "inference_completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "prediction_files": task_files,
        "frame_audit_file": "frame_audit.jsonl",
        "data_exclusions_file": "data_exclusions.jsonl",
    })
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
