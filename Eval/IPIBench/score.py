#!/usr/bin/env python3
"""Run the nine official IPIBench scoring scripts and save structured metrics."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from protocol import TASK_PATHS


HERE = Path(__file__).resolve().parent
DEFAULT_EVALUATE_ROOT = HERE / "official_evaluate"
DEFAULT_BENCHMARK_ROOT = HERE / "scoring_annotations"


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def score_task(
    python_bin: str,
    evaluate_root: Path,
    benchmark_root: Path,
    run_dir: Path,
    task_path: str,
) -> dict[str, Any]:
    script = evaluate_root / f"{task_path}.py"
    result = run_dir / "predictions" / f"{task_path}.json"
    benchmark = benchmark_root / f"{task_path}.json"
    result_data = json.loads(result.read_text(encoding="utf-8"))
    benchmark_data = json.loads(benchmark.read_text(encoding="utf-8"))
    if len(result_data) != len(benchmark_data):
        raise ValueError(
            f"{task_path} requires full predictions: result={len(result_data)}, "
            f"benchmark={len(benchmark_data)}"
        )
    result_ids = {str(item["id"]) for item in result_data}
    benchmark_ids = {str(item["id"]) for item in benchmark_data}
    if result_ids != benchmark_ids:
        raise ValueError(f"{task_path} prediction IDs do not match benchmark IDs")

    command = [
        python_bin,
        str(script),
        "--result",
        str(result),
        "--benchmark",
        str(benchmark),
    ]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    raw = completed.stdout
    log_path = run_dir / "official_scores" / f"{task_path}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(raw, encoding="utf-8")

    percentages = [float(value) for value in re.findall(r"([0-9]+(?:\.[0-9]+)?)%", raw)]
    if not percentages:
        raise ValueError(f"no percentage found in official evaluator output for {task_path}:\n{raw}")
    return {
        "score_percent": percentages[-1],
        "all_percentages": percentages,
        "official_log": str(log_path.relative_to(run_dir)),
        "raw_output": raw,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--python-bin", default="python3")
    parser.add_argument("--evaluate-root", type=Path, default=DEFAULT_EVALUATE_ROOT)
    parser.add_argument("--benchmark-root", type=Path, default=DEFAULT_BENCHMARK_ROOT)
    parser.add_argument("--tasks", nargs="*")
    args = parser.parse_args()

    manifest_path = args.run_dir / "run.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("limit") is not None:
        raise ValueError("official IPIBench evaluators require a full dataset run (without --limit)")
    tasks = args.tasks or manifest["tasks"]
    metrics: dict[str, Any] = {"tasks": {}}
    for task_path in tasks:
        metrics["tasks"][task_path] = score_task(
            args.python_bin,
            args.evaluate_root,
            args.benchmark_root,
            args.run_dir,
            task_path,
        )
        print(f"{task_path}: {metrics['tasks'][task_path]['score_percent']:.2f}")

    metrics["macro_average_percent"] = sum(
        value["score_percent"] for value in metrics["tasks"].values()
    ) / len(metrics["tasks"])
    print(f"IPIBench macro average: {metrics['macro_average_percent']:.2f}")
    write_json(args.run_dir / "metrics.json", metrics)
    complete = manifest.get("is_full_run") and set(tasks) == set(TASK_PATHS)
    manifest.update({
        "status": "complete" if complete else "task_complete",
        "completed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "metrics_file": "metrics.json",
    })
    write_json(manifest_path, manifest)


if __name__ == "__main__":
    main()
