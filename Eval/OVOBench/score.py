#!/usr/bin/env python3
"""Score OVOBench predictions following the official OVO-Bench scoring rules."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path


TASK_GROUPS = {
    "backward": ("EPM", "ASI", "HLD"),
    "realtime": ("STU", "OJR", "ATR", "ACR", "OCR", "FPD"),
    "forward": ("REC", "SSR", "CRR"),
}


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def official_contains(response: str | None, answer: str) -> int:
    return int(response is not None and answer in response)


def forward_score(item: dict) -> list[int]:
    scores = []
    for test in item["test_info"]:
        response = test.get("response")
        if item["task"] == "REC":
            digits = "".join(character for character in (response or "") if character.isdigit())
            scores.append(int(digits == str(test["count"])))
        else:
            if (response == "N" and test["type"] == 0) or (response == "Y" and test["type"] == 1):
                scores.append(1)
                continue
            answer = "Yes" if test["type"] == 1 else "No"
            scores.append(official_contains(response, answer))
    return scores


def calculate(predictions: dict) -> dict:
    grouped: dict[str, dict[str, list[int]]] = {
        group: defaultdict(list) for group in TASK_GROUPS
    }
    for group in ("backward", "realtime"):
        for item in predictions[group]:
            grouped[group][item["task"]].append(
                official_contains(item.get("response"), item["ground_truth"])
            )
    for item in predictions["forward"]:
        grouped["forward"][item["task"]].extend(forward_score(item))

    metrics = {"groups": {}, "tasks": {}}
    group_averages = []
    for group, task_names in TASK_GROUPS.items():
        task_scores = []
        for task in task_names:
            values = grouped[group].get(task, [])
            if not values:
                continue
            accuracy = sum(values) / len(values)
            metrics["tasks"][task] = {
                "accuracy": accuracy,
                "accuracy_percent": accuracy * 100,
                "correct": sum(values),
                "total": len(values),
            }
            task_scores.append(accuracy)
        if task_scores:
            average = sum(task_scores) / len(task_scores)
            metrics["groups"][group] = {
                "average": average,
                "average_percent": average * 100,
            }
            group_averages.append(average)
    if group_averages:
        overall = sum(group_averages) / len(group_averages)
        metrics["overall"] = overall
        metrics["overall_percent"] = overall * 100
    return metrics


def write_csv(path: Path, metrics: dict) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["level", "name", "score_percent", "correct", "total"])
        for task, value in metrics["tasks"].items():
            writer.writerow(["task", task, f"{value['accuracy_percent']:.6f}", value["correct"], value["total"]])
        for group, value in metrics["groups"].items():
            writer.writerow(["group", group, f"{value['average_percent']:.6f}", "", ""])
        if "overall_percent" in metrics:
            writer.writerow(["overall", "overall", f"{metrics['overall_percent']:.6f}", "", ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="ours")
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()

    predictions = json.loads((args.run_dir / "predictions.json").read_text(encoding="utf-8"))
    metrics = calculate(predictions)
    write_json(args.run_dir / "metrics.json", metrics)
    write_csv(args.run_dir / "metrics.csv", metrics)

    manifest_path = args.run_dir / "run.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        present_tasks = set(metrics["tasks"])
        full_counts = sum(len(predictions[group]) for group in TASK_GROUPS) == 1640
        complete = manifest.get("is_full_run") and present_tasks == set(sum(TASK_GROUPS.values(), ())) and full_counts
        manifest.update({
            "status": "complete" if complete else "partial_complete",
            "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "metrics_file": "metrics.json",
            "metrics_csv": "metrics.csv",
        })
        write_json(manifest_path, manifest)

    for group, value in metrics["groups"].items():
        print(f"{group}: {value['average_percent']:.2f}")
    if "overall_percent" in metrics:
        print(f"total: {metrics['overall_percent']:.2f}")


if __name__ == "__main__":
    main()
