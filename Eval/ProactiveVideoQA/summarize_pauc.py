#!/usr/bin/env python3
"""Summarize per-dataset ProactiveVideoQA PAUC metric files into a single JSON summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASETS = ("WEB", "EGO", "TV", "VAD")
OMEGAS = ("0.0", "0.5", "1.0")


def parse_entry(value: str) -> tuple[str, Path]:
    try:
        name, raw_path = value.split("=", 1)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("entries must use NAME=RUN_DIR") from exc
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("entries must use non-empty NAME=RUN_DIR")
    return name, Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metric-label", required=True, help="suffix in metrics-<suffix>.json")
    parser.add_argument("--entry", action="append", required=True, type=parse_entry)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--judge-model", default="", help="Judge model name (required)")
    args = parser.parse_args()
    if not args.judge_model.strip():
        parser.error("--judge-model is required and must not be empty")

    models = {}
    for name, run_dir in args.entry:
        datasets = {}
        for dataset in DATASETS:
            metric_path = run_dir / "score" / dataset / f"metrics-{args.metric_label}.json"
            if not metric_path.is_file():
                raise FileNotFoundError(metric_path)
            datasets[dataset] = json.loads(metric_path.read_text(encoding="utf-8"))
        macro = {
            omega: sum(datasets[dataset][omega]["mean_auc"] for dataset in DATASETS) / len(DATASETS)
            for omega in OMEGAS
        }
        total_turns = sum(datasets[dataset]["0.5"]["num_turns"] for dataset in DATASETS)
        weighted = {
            omega: sum(
                datasets[dataset][omega]["mean_auc"] * datasets[dataset][omega]["num_turns"]
                for dataset in DATASETS
            ) / total_turns
            for omega in OMEGAS
        }
        models[name] = {
            "run_dir": str(run_dir),
            "datasets": datasets,
            "macro_average": macro,
            "turn_weighted_average": weighted,
        }

    payload = {
        "judge_model": args.judge_model,
        "metric_label": args.metric_label,
        "primary_omega": 0.5,
        "models": models,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, data in models.items():
        print(f"{name}: PAUC@omega=0.5 macro={data['macro_average']['0.5'] * 100:.2f}%")


if __name__ == "__main__":
    main()
