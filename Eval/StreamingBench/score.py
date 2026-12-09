#!/usr/bin/env python3
"""Score StreamingBench predictions using official count.py."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from count import count
from evaluate import DEFAULT_DATA, choice, seconds


MCQ_TASKS = ("real", "omni", "sqa")


def normalize_mcq_predictions(run_dir: Path, tasks: list[str], model: str) -> int:
    """Sync MCQ choice letters from audited raw model outputs when available."""
    audit_path = run_dir / "frame_audit.jsonl"
    if not audit_path.is_file():
        return 0
    audited: dict[tuple[str, str, int, str], str] = {}
    with audit_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            task = row.get("task")
            if task not in MCQ_TASKS or row.get("call_type") != "answer":
                continue
            trace = row.get("adapter_trace") or {}
            if "scorable_output" not in trace:
                raise ValueError(f"audit record missing scorable_output: {audit_path}")
            key = (
                task,
                Path(row["source_video"]).name,
                int(row["visible_end"]),
                row["question"],
            )
            audited[key] = choice(str(trace["scorable_output"] or ""))

    changed = 0
    for task in tasks:
        if task not in MCQ_TASKS:
            continue
        prediction_path = run_dir / f"predictions_{task}.json"
        if not prediction_path.is_file():
            continue
        data = json.loads(prediction_path.read_text(encoding="utf-8"))
        sequences = data if task == "sqa" else [data]
        task_changed = 0
        for sequence in sequences:
            for subset in sequence:
                video = Path(subset["video_path"]).name
                for question in subset["questions"]:
                    if "options" not in question or not question.get(model):
                        continue
                    current = question[model]
                    if current == [""]:
                        continue
                    key = (
                        task,
                        video,
                        seconds(question["time_stamp"]),
                        question["question"],
                    )
                    if key not in audited:
                        raise ValueError(f"missing audit entry for prediction: {key}")
                    expected = [audited[key]]
                    if current != expected:
                        question[model] = expected
                        task_changed += 1
        if task_changed:
            changed += task_changed
            temporary = prediction_path.with_suffix(".json.tmp")
            temporary.write_text(
                json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            os.replace(temporary, prediction_path)
    return changed


def question_keys(task: str, data: list) -> list[tuple[str, str, str]]:
    rows = []
    sequences = data if task == "sqa" else [data]
    for sequence in sequences:
        for subset in sequence:
            video = Path(subset["video_path"]).name
            for question in subset["questions"]:
                rows.append((video, question["time_stamp"], question["question"]))
    return rows


def validate_prediction_coverage(run_dir: Path, data_root: Path, tasks: list[str], model: str,
                                 limit: int | None = None) -> None:
    for task in tasks:
        prediction = json.loads(
            (run_dir / f"predictions_{task}.json").read_text(encoding="utf-8")
        )
        source = json.loads(
            (data_root / "questions" / f"questions_{task}.json").read_text(encoding="utf-8")
        )
        if limit is not None:
            source = source[:limit]
        if question_keys(task, prediction) != question_keys(task, source):
            raise ValueError(f"{task} predictions do not match official sample order")
        sequences = prediction if task == "sqa" else [prediction]
        missing = [
            (Path(subset["video_path"]).name, question["time_stamp"])
            for sequence in sequences
            for subset in sequence
            for question in subset["questions"]
            if model not in question
        ]
        if missing:
            raise ValueError(f"{task} missing {len(missing)} predictions, e.g. {missing[:5]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ours")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--tasks", nargs="+", default=["real", "omni", "sqa", "proactive"])
    args = parser.parse_args()

    original_directory = Path.cwd()
    run_dir = args.run_dir.resolve()
    manifest_path = run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_data_root = args.data_root or Path(manifest.get("data_root") or DEFAULT_DATA)
    data_root = raw_data_root if raw_data_root.is_dir() else DEFAULT_DATA
    data_root = data_root.resolve()

    normalize_mcq_predictions(run_dir, args.tasks, args.model)
    validate_prediction_coverage(
        run_dir, data_root, args.tasks, manifest.get("adapter_profile", args.model),
        manifest.get("limit"),
    )
    metrics = {"tasks": {}}
    try:
        for task in args.tasks:
            task_dir = run_dir / "official_stats" / task
            task_dir.mkdir(parents=True, exist_ok=True)
            os.chdir(task_dir)
            count(argparse.Namespace(
                model=args.model,
                task=task,
                src=run_dir / f"predictions_{task}.json",
            ))
            stats_path = task_dir / f"{args.model}_stats.json"
            metrics["tasks"][task] = json.loads(stats_path.read_text(encoding="utf-8"))
    finally:
        os.chdir(original_directory)

    total_questions = 0
    present_questions = set()
    for task in args.tasks:
        source = json.loads(
            (data_root / "questions" / f"questions_{task}.json").read_text(encoding="utf-8")
        )
        if manifest.get("limit") is not None:
            source = source[:manifest["limit"]]
        total_questions += len(question_keys(task, source))
        sequences = source if task == "sqa" else [source]
        present_questions.update(
            (task, Path(subset["video_path"]).name, question["time_stamp"])
            for sequence in sequences for subset in sequence for question in subset["questions"]
        )
    exclusions = [
        row for row in (manifest.get("data_exclusions") or [])
        if (row["task"], row["video"], row["time_stamp"]) in present_questions
    ]
    metrics["coverage"] = {
        "official_questions": total_questions,
        "evaluated_questions": total_questions - len(exclusions),
        "excluded_questions": len(exclusions),
        "exclusions": exclusions,
    }

    correct = total = 0
    for task, stats in metrics["tasks"].items():
        for name, value in stats.items():
            if name == "total" or not isinstance(value, dict):
                continue
            correct += value.get("answer_correct", value.get("correct", 0))
            total += value.get("total", 0)
    metrics["overall"] = {
        "correct": correct,
        "total": total,
        "percent": 100 * correct / total if total else None,
    }
    if metrics["overall"]["percent"] is not None:
        print(f"StreamingBench overall: {metrics['overall']['percent']:.2f} ({correct}/{total})")

    metrics_path = run_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    complete = manifest.get("is_full_run") and set(metrics["tasks"]) == {"real", "omni", "sqa", "proactive"}
    manifest.update({
        "status": "complete" if complete else "partial_complete",
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "metrics_file": metrics_path.name,
    })
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
