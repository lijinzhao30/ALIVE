#!/usr/bin/env python3
"""Prepare batch inputs, process judge outputs, and compute PAUC metrics via the official functions."""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path


def load_official(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("official_proactive_videoqa_pauc", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sanitize_label(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "judge"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("batch_input", "batch_output", "metric"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", required=True, choices=("WEB", "EGO", "TV", "VAD"))
    parser.add_argument("--official-script", type=Path, required=True)
    parser.add_argument("--judge-model", default="", help="Judge model name (required)")
    parser.add_argument("--metric-label", default="")
    parser.add_argument("--batch-input-file", type=Path)
    parser.add_argument("--batch-output-file", type=Path)
    parser.add_argument("--metrics-file", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    if not args.judge_model.strip():
        parser.error("--judge-model is required and must not be empty")
    label = args.metric_label.strip() or sanitize_label(args.judge_model)

    official = load_official(args.official_script)
    manifest = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    if manifest["status"] == "dry_run_complete" and not args.allow_partial:
        raise ValueError("dry-run outputs cannot be scored")
    prediction = args.run_dir / "predictions" / f"{args.dataset}.jsonl"
    gold = args.data_root / args.dataset / "anno.json"
    predictions = read_jsonl(prediction)
    annotation = json.loads(gold.read_text(encoding="utf-8"))
    pred_ids = [row["question_id"] for row in predictions]
    gold_ids = [row["question_id"] for row in annotation]
    if len(pred_ids) != len(set(pred_ids)) or not set(pred_ids) <= set(gold_ids):
        raise ValueError("prediction question_id values are duplicated or outside official annotations")
    if not args.allow_partial and set(pred_ids) != set(gold_ids):
        raise ValueError("full dataset coverage is required for official PAUC scoring")

    score_dir = args.run_dir / "score" / args.dataset
    score_dir.mkdir(parents=True, exist_ok=True)
    batch_input = args.batch_input_file or (score_dir / f"batch_input-{label}.jsonl")
    judged = score_dir / f"judged-{label}.json"

    if args.stage == "batch_input":
        official.create_openai_batch_input(
            str(prediction), str(gold), str(batch_input), -1, args.judge_model
        )
        print(f"Batch input written: {batch_input}")
        return
    if args.stage == "batch_output":
        if args.batch_output_file is None:
            parser.error("--batch-output-file is required for batch_output stage")
        expected = [row["custom_id"] for row in read_jsonl(batch_input)]
        returned = read_jsonl(args.batch_output_file)
        actual = [row["custom_id"] for row in returned]
        if len(actual) != len(set(actual)) or set(actual) != set(expected):
            raise ValueError("batch judge output is incomplete or contains duplicate custom_id entries")
        official.process_openai_batch_output(
            str(prediction), str(gold), str(args.batch_output_file), str(judged)
        )
        print(f"Processed judge scores: {judged}")
        return

    result = {
        str(omega): official.stat_metric(str(judged), omega=omega, max_score=2)
        for omega in (0.0, 0.5, 1.0)
    }
    result = {
        key: {
            name: float(value) if name == "mean_auc" else int(value)
            for name, value in metrics.items()
        }
        for key, metrics in result.items()
    }
    target = args.metrics_file or (score_dir / f"metrics-{label}.json")
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{args.dataset} PAUC(omega=0.5): {result['0.5']['mean_auc'] * 100:.2f}%")


if __name__ == "__main__":
    main()
