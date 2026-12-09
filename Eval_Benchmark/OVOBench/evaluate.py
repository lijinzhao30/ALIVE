#!/usr/bin/env python3
"""Run OVOBench evaluation and write official-format predictions."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frames import check_ffmpeg, official_cutoff
from model_adapter import (
    MESSAGE_FORMAT, REQUEST_PARAMETERS, ROOT, SETTING, VIDEO_INPUT_INTERFACE, OursOVOAdapter,
)
from official_prompts import (
    BR_PROMPT_TEMPLATE, CRR_PROMPT_TEMPLATE, REC_PROMPT_TEMPLATE, SSR_PROMPT_TEMPLATE,
)


DEFAULT_ANNO = ROOT / "annotations" / "ovo_bench_new.json"
TASKS = ("EPM", "ASI", "HLD", "STU", "OJR", "ATR", "ACR", "OCR", "FPD", "REC", "SSR", "CRR")
BACKWARD = {"EPM", "ASI", "HLD"}
REALTIME = {"STU", "OJR", "ATR", "ACR", "OCR", "FPD"}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def build_prompt(item: dict[str, Any], index: int | None = None) -> str:
    """Format official OVO-Bench prompt templates."""
    task = item["task"]
    if task in BACKWARD | REALTIME:
        options = "; ".join(
            f"{chr(65 + option_index)}. {option}" for option_index, option in enumerate(item["options"])
        ) + ";"
        return BR_PROMPT_TEMPLATE.format(item["question"], options)
    if task == "REC":
        return REC_PROMPT_TEMPLATE.format("How many times did they " + item["activity"] + "?")
    if task == "SSR":
        return SSR_PROMPT_TEMPLATE.format(item["test_info"][index]["step"])
    if task == "CRR":
        return CRR_PROMPT_TEMPLATE.format(item["question"])
    raise ValueError(f"unknown OVO task: {task}")


def evaluate_item(adapter: OursOVOAdapter, item: dict[str, Any], chunks: Path, audit) -> tuple[str, dict[str, Any]]:
    task = item["task"]

    def call(clip: str, prompt: str, realtime, test_index: int | None = None) -> str:
        answer, record = adapter.run(chunks / clip, prompt, official_cutoff(realtime))
        audit.write(json.dumps({
            "task": task, "id": item["id"], "test_index": test_index,
            "raw_annotation_realtime": realtime, **record,
        }, ensure_ascii=False) + "\n")
        audit.flush()
        return answer

    if task in BACKWARD | REALTIME:
        result = {
            "id": item["id"], "video": item["video"], "task": task,
            "question": item["question"],
            "response": call(f"{item['id']}.mp4", build_prompt(item), item["realtime"]),
            "ground_truth": chr(65 + item["gt"]),
        }
        return ("backward" if task in BACKWARD else "realtime"), result

    copied = dict(item)
    copied["test_info"] = [dict(test) for test in item["test_info"]]
    for index, test_info in enumerate(copied["test_info"]):
        test_info["response"] = call(
            f"{item['id']}_{index}.mp4", build_prompt(copied, index), test_info["realtime"], index,
        )
    return "forward", copied


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--server-host", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, required=True)
    parser.add_argument("--video-root", type=Path, required=True, help="official chunked_videos directory")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--frame-cache", type=Path, required=True)
    parser.add_argument("--anno-path", type=Path, default=DEFAULT_ANNO)
    parser.add_argument("--limit", type=int, help="run the first N annotation items only")
    args = parser.parse_args()

    ffmpeg_info = check_ffmpeg()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = args.run_dir / "predictions.json"
    manifest_path = args.run_dir / "run.json"
    manifest = {
        "benchmark": "OVO-Bench",
        "model": "ours",
        "model_path": str(args.model_path),
        "setting": SETTING,
        "run_id": args.run_dir.name,
        "status": "running",
        "started_at": now(),
        "tasks": list(TASKS),
        "limit": args.limit,
        "is_full_run": args.limit is None,
        "video_input_interface": VIDEO_INPUT_INTERFACE,
        "image_message_format": MESSAGE_FORMAT,
        "frame_selection": "last_up_to_30_seconds_at_1fps_no_future_no_padding",
        "frame_audit_file": "frame_audit.jsonl",
        "ffmpeg": ffmpeg_info,
        "request_parameters": REQUEST_PARAMETERS,
        "annotation": args.anno_path.name,
        "video_root": str(args.video_root),
    }
    write_json(manifest_path, manifest)

    annotations = json.loads(args.anno_path.read_text(encoding="utf-8"))
    selected = annotations[:args.limit] if args.limit is not None else annotations
    adapter = OursOVOAdapter(args.server_host, args.server_port, args.frame_cache)
    results: dict[str, list[dict[str, Any]]] = {"backward": [], "realtime": [], "forward": []}
    calls = 0
    with (args.run_dir / "frame_audit.jsonl").open("w", encoding="utf-8") as audit:
        for position, item in enumerate(selected, 1):
            group, result = evaluate_item(adapter, item, args.video_root, audit)
            results[group].append(result)
            calls += len(result["test_info"]) if group == "forward" else 1
            write_json(prediction_path, results)
            if position % 20 == 0 or position == len(selected):
                print(f"OVOBench: {position}/{len(selected)}", flush=True)

    manifest.update({
        "status": "inference_complete",
        "inference_completed_at": now(),
        "selected_items": len(selected),
        "model_calls": calls,
        "result_items": {group: len(values) for group, values in results.items()},
        "prediction_file": prediction_path.name,
    })
    write_json(manifest_path, manifest)
    print(prediction_path)


if __name__ == "__main__":
    main()
