"""Shared timeline protocol and official result schema for the nine IPIBench tasks."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TASK_PATHS = (
    "Proactive_Monitoring/Proactive_Timing",
    "Proactive_Monitoring/Proactive_Understanding",
    "Proactive_Monitoring/Repeated_Proactiveness",
    "Proactive_Task_Management/Multi_task_Management",
    "Proactive_Task_Management/Task_Cancellation",
    "Proactive_Task_Management/Task_Modification",
    "Interleaved_Reactive_Proactive/Reactive_after_Proactive",
    "Interleaved_Reactive_Proactive/Reactive_to_Proactive",
    "Interleaved_Reactive_Proactive/Reactive_under_Proactive",
)


@dataclass(frozen=True)
class Phase:
    kind: str
    times: tuple[int, ...]
    index: int = 0


@dataclass(frozen=True)
class ParsedOutput:
    action: str
    text: str
    normalized: str
    raw: str


def _window(sample: dict[str, Any], trigger: int, before: int = 4, after: int = 4) -> tuple[int, ...]:
    start = max(int(sample["video_st"]), trigger - before)
    end = min(int(sample["video_ed"]), trigger + after)
    return tuple(range(start, end + 1))


def _question_time(sample: dict[str, Any], index: int) -> int:
    return int(sample["question"][index]["t"])


def query_visual_cutoff(sample: dict[str, Any], index: int) -> int:
    """When a reactive query arrives at t, only frames up to t - 1 are visible."""
    query = sample["question"][index]
    query_time = int(query["t"])
    return query_time - 1 if str(query.get("type", "")).lower() == "reactive" else query_time


def build_phases(task_name: str, sample: dict[str, Any]) -> list[Phase]:
    """Build causal query and trigger-window evaluation phases for one sample."""
    questions = sample["question"]
    answers = sample["answer"]
    phases: list[Phase] = [Phase("query", (_question_time(sample, 0),), 0)]

    if task_name in {"Proactive_Timing", "Proactive_Understanding"}:
        phases.append(Phase("trigger", _window(sample, int(answers[0]["trigger_time"])), 0))
        return phases

    if task_name == "Repeated_Proactiveness":
        for index, answer in enumerate(answers):
            phases.append(Phase("trigger", _window(sample, int(answer["trigger_time"])), index))
        return phases

    if task_name == "Multi_task_Management":
        first_trigger = int(answers[0]["trigger_time"])
        first_end = int(answers[0]["end_time"])
        first = tuple(
            range(
                max(int(sample["video_st"]), first_trigger - 4),
                min(first_trigger + 4, first_end + 1) + 1,
            )
        )
        second_trigger = int(answers[1]["trigger_time"])
        second = tuple(
            range(
                max(first_end + 1, second_trigger - 4),
                min(int(sample["video_ed"]), second_trigger + 4) + 1,
            )
        )
        return phases + [Phase("trigger", first, 0), Phase("trigger", second, 1)]

    if task_name == "Task_Cancellation":
        cancel_time = _question_time(sample, 1)
        first_trigger = int(answers[0]["trigger_time"])
        first = tuple(
            range(
                max(int(sample["video_st"]), first_trigger - 4),
                min(int(sample["video_ed"]), cancel_time - 1, first_trigger + 4) + 1,
            )
        )
        cancelled_trigger = int(answers[1]["trigger_time"])
        cancelled = tuple(
            range(
                max(cancel_time, cancelled_trigger - 2),
                min(int(sample["video_ed"]), cancelled_trigger + 4) + 1,
            )
        )
        return phases + [
            Phase("trigger", first, 0),
            Phase("query", (cancel_time,), 1),
            Phase("cancel_check", cancelled, 1),
        ]

    if task_name == "Task_Modification":
        modify_time = _question_time(sample, 1)
        first_trigger = int(answers[0]["trigger_time"])
        first = tuple(
            range(
                max(int(sample["video_st"]), first_trigger - 4),
                min(int(sample["video_ed"]), modify_time - 1, first_trigger + 4) + 1,
            )
        )
        second = _window(sample, int(answers[1]["trigger_time"]))
        second = tuple(second_value for second_value in second if second_value >= modify_time)
        return phases + [
            Phase("trigger", first, 0),
            Phase("query", (modify_time,), 1),
            Phase("trigger", second, 1),
        ]

    if task_name == "Reactive_after_Proactive":
        reactive_time = _question_time(sample, 1)
        trigger = int(answers[0]["trigger_time"])
        proactive = tuple(value for value in _window(sample, trigger) if value < reactive_time)
        return phases + [Phase("trigger", proactive, 0), Phase("query", (reactive_time,), 1)]

    if task_name == "Reactive_to_Proactive":
        proactive_query_time = _question_time(sample, 1)
        proactive = tuple(
            value
            for value in _window(sample, int(answers[1]["trigger_time"]))
            if value >= proactive_query_time
        )
        return phases + [
            Phase("query", (proactive_query_time,), 1),
            Phase("trigger", proactive, 1),
        ]

    if task_name == "Reactive_under_Proactive":
        for index in range(1, len(questions)):
            phases.append(Phase("query", (_question_time(sample, index),), index))
        trigger = int(answers[0]["trigger_time"])
        last_reactive_time = int(answers[len(questions) - 1]["trigger_time"])
        proactive = tuple(value for value in _window(sample, trigger) if value >= last_reactive_time)
        phases.append(Phase("trigger", proactive, 0))
        return phases

    raise ValueError(f"unknown IPIBench task: {task_name}")


def parse_output(
    raw: str | None,
    response_markers: tuple[str, ...] = ("</response>",),
    silence_markers: tuple[str, ...] = ("</silence>",),
    unmarked_response: bool = True,
) -> ParsedOutput:
    text = str(raw or "").replace("<|im_end|>", "").replace("<|endoftext|>", "").strip()
    lowered = text.lower()
    markers = []
    for action, native_markers in (
        ("response", response_markers),
        ("silence", silence_markers),
    ):
        for marker in native_markers:
            position = lowered.find(marker.lower())
            if position >= 0:
                markers.append((position, action, marker))
    if markers:
        position, action, marker = min(markers)
        if action == "silence":
            return ParsedOutput("silence", "", "</silence>", text)
        body = text[position + len(marker) :].strip()
        normalized = "</response>" if not body else f"</response> {body}"
        return ParsedOutput("response", body, normalized, text)
    if text and unmarked_response:
        return ParsedOutput("response", text, f"</response> {text}", text)
    action = "invalid" if text else "silence"
    return ParsedOutput(action, "", "</silence>", text)


def result_text(output: ParsedOutput) -> str:
    return output.text if output.text else output.normalized


def finalize_sample(
    task_name: str,
    sample: dict[str, Any],
    query_outputs: dict[int, ParsedOutput],
    trigger_outputs: dict[int, tuple[int, ParsedOutput]],
    cancel_outputs: list[ParsedOutput],
) -> dict[str, Any]:
    """Format outputs into the JSON schema expected by the nine official evaluators."""
    result = copy.deepcopy(sample)
    trigger_times = {index: value[0] for index, value in trigger_outputs.items()}

    if task_name == "Proactive_Timing":
        result["result_time"] = trigger_times.get(0, -1)
    elif task_name == "Proactive_Understanding":
        hit = trigger_outputs.get(0)
        result["result_time"] = hit[0] if hit else -1
        result["result_text"] = result_text(hit[1]) if hit else "</silence>"
    elif task_name in {"Repeated_Proactiveness", "Multi_task_Management", "Task_Modification"}:
        result["result_time"] = [trigger_times.get(index, -1) for index in range(len(sample["answer"]))]
    elif task_name == "Task_Cancellation":
        result["result_time"] = trigger_times.get(0, -1)
        result["cancel"] = [output.normalized for output in cancel_outputs]
    elif task_name == "Reactive_after_Proactive":
        result["result"] = [
            trigger_times.get(0, -1),
            result_text(query_outputs.get(1, parse_output(""))),
        ]
    elif task_name == "Reactive_to_Proactive":
        result["result"] = [
            result_text(query_outputs.get(0, parse_output(""))),
            trigger_times.get(1, -1),
        ]
    elif task_name == "Reactive_under_Proactive":
        reactive = [
            result_text(query_outputs.get(index, parse_output("")))
            for index in range(1, len(sample["question"]))
        ]
        result["result"] = [trigger_times.get(0, -1), *reactive]
    else:
        raise ValueError(f"unknown IPIBench task: {task_name}")
    return result


def frame_path(image_root: Path, task_path: str, sample_id: str, second: int) -> Path:
    base = image_root / task_path / sample_id
    for suffix in (".png", ".jpg", ".jpeg"):
        candidate = base / f"{second}{suffix}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(base / f"{second}.png")
