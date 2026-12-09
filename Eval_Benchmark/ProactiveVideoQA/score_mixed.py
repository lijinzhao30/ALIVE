#!/usr/bin/env python3
"""Score a mixed-FPS ProactiveVideoQA run using the official PAUC calculation and an LLM judge API."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATASETS = ("WEB", "EGO", "TV", "VAD")
EXPECTED_SAMPLES = {"WEB": 500, "EGO": 326, "TV": 500, "VAD": 101}


def sanitize_label(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "judge"


def execute(arguments: list[str]) -> None:
    subprocess.run([sys.executable, "-B", *arguments], check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path,
        default=Path("outputs") / "ProactiveVideoQA" / "mixed",
    )
    parser.add_argument("--data-root", type=Path, default=HERE / "annotations")
    parser.add_argument(
        "--official-script", type=Path,
        default=HERE / "official" / "judge_llm_scores_openai.py",
    )
    parser.add_argument("--judge-model", default="", help="Judge model name (required)")
    parser.add_argument("--api-base", default="", help="OpenAI-compatible base URL or Azure endpoint (required)")
    parser.add_argument("--api-key", default="", help="API key for the judge endpoint (required)")
    parser.add_argument("--api-version", default="", help="Optional Azure OpenAI API version")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--model-label", default="ours")
    args = parser.parse_args()

    if args.workers < 1:
        parser.error("--workers must be positive")
    if not args.judge_model.strip():
        parser.error("--judge-model is required and must not be empty")
    if not args.api_base.strip():
        parser.error("--api-base is required and must not be empty")
    if not args.api_key.strip():
        parser.error("--api-key is required and must not be empty")

    label = sanitize_label(args.judge_model)
    run_manifest = json.loads((args.run_dir / "run.json").read_text(encoding="utf-8"))
    if run_manifest.get("status") != "inference_complete":
        raise ValueError(f"mixed run is not inference_complete: {args.run_dir}")

    for dataset in DATASETS:
        prediction = args.run_dir / "predictions" / f"{dataset}.jsonl"
        count = sum(1 for line in prediction.open(encoding="utf-8") if line.strip())
        if count != EXPECTED_SAMPLES[dataset]:
            raise ValueError(f"{dataset} prediction count mismatch: {count} (expected {EXPECTED_SAMPLES[dataset]})")

        score_dir = args.run_dir / "score" / dataset
        batch_input = score_dir / f"batch_input-{label}.jsonl"
        batch_output = score_dir / f"batch_output-{label}.jsonl"
        common = [
            str(HERE / "score.py"),
            "--run-dir", str(args.run_dir),
            "--data-root", str(args.data_root),
            "--dataset", dataset,
            "--official-script", str(args.official_script),
            "--judge-model", args.judge_model,
            "--metric-label", label,
        ]
        if not batch_input.is_file():
            execute([*common, "--stage", "batch_input", "--batch-input-file", str(batch_input)])

        judge_cmd = [
            str(HERE / "llm_judge.py"),
            "--batch-input", str(batch_input),
            "--output", str(batch_output),
            "--workers", str(args.workers),
            "--judge-model", args.judge_model,
            "--api-base", args.api_base,
            "--api-key", args.api_key,
        ]
        if args.api_version.strip():
            judge_cmd.extend(["--api-version", args.api_version])
        execute(judge_cmd)

        execute([
            *common, "--stage", "batch_output",
            "--batch-input-file", str(batch_input),
            "--batch-output-file", str(batch_output),
        ])
        execute([
            *common, "--stage", "metric",
            "--metrics-file", str(score_dir / f"metrics-{label}.json"),
        ])

    execute([
        str(HERE / "summarize_pauc.py"),
        "--metric-label", label,
        "--judge-model", args.judge_model,
        "--entry", f"{args.model_label}={args.run_dir}",
        "--output", str(args.run_dir / "score" / f"summary-{label}.json"),
    ])


if __name__ == "__main__":
    main()
