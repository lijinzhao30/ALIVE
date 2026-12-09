#!/usr/bin/env python3
"""Merge WEB (2 FPS) and EGO/TV/VAD (1 FPS) predictions into one mixed run directory."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path


DATASET_SAMPLES = {
    "WEB": 500,
    "EGO": 326,
    "TV": 500,
    "VAD": 101,
}

EXPECTED_INFERENCE = {
    "history_frames": 30,
    "history_policy": "web_chunk_retain",
    "retain_frames": 10,
    "auto_confirm_monitoring": False,
    "max_tokens": 256,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "image_max_pixels": 786432,
    "image_short_edge": 480,
    "input_format": "no_time/query-before-image",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_source(run: Path, *, web: bool) -> dict:
    manifest = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "inference_complete":
        raise ValueError(f"source inference is not complete: {run}")
    config = manifest["config"]
    for key, value in EXPECTED_INFERENCE.items():
        if config.get(key) != value:
            raise ValueError(f"source setting mismatch: {key}={config.get(key)!r}, expected {value!r}")
    expected_profile = (
        "ours_continuous_mixed_web_2fps" if web
        else "ours_continuous_mixed_rest_1fps"
    )
    if config.get("protocol_profile") != expected_profile:
        raise ValueError(f"unexpected protocol_profile: {config.get('protocol_profile')}")
    expected_sampling = (
        "explicit_at_or_before_tick_2fps_source_indices" if web
        else "explicit_round_near_1fps_source_indices"
    )
    if config.get("frame_sampling") != expected_sampling:
        raise ValueError(f"unexpected frame_sampling: {config.get('frame_sampling')}")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--web-run", type=Path, required=True)
    parser.add_argument("--rest-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    web_manifest = validate_source(args.web_run, web=True)
    rest_manifest = validate_source(args.rest_run, web=False)
    web_limit = web_manifest["config"].get("limit_samples")
    rest_limit = rest_manifest["config"].get("limit_samples")
    if web_limit != rest_limit:
        raise ValueError(f"mismatched limit_samples between WEB ({web_limit}) and EGO/TV/VAD ({rest_limit})")

    args.output.mkdir(parents=True, exist_ok=True)
    predictions = args.output / "predictions"
    predictions.mkdir(exist_ok=True)
    for dataset, source in {
        "WEB": args.web_run,
        "EGO": args.rest_run,
        "TV": args.rest_run,
        "VAD": args.rest_run,
    }.items():
        source_prediction = source / "predictions" / f"{dataset}.jsonl"
        values = read_jsonl(source_prediction)
        full_count = DATASET_SAMPLES[dataset]
        expected = min(web_limit, full_count) if web_limit is not None else full_count
        if len(values) != expected or len({row["question_id"] for row in values}) != expected:
            raise ValueError(f"{dataset} predictions are incomplete or duplicated ({len(values)}/{expected})")
        shutil.copy2(source_prediction, predictions / f"{dataset}.jsonl")

    (args.output / "run.json").write_text(json.dumps({
        "status": "inference_complete",
        "model": "ours",
        "is_full_run": web_limit is None,
        "limit_samples": web_limit,
        "protocol": "ours_continuous_mixed_causal_offline_WEB_2fps_EGO_TV_VAD_1fps",
        "frames_per_second": {"WEB": 2, "EGO": 1, "TV": 1, "VAD": 1},
        "inference": EXPECTED_INFERENCE,
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
