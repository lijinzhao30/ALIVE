#!/usr/bin/env python3
"""Prepare a runtime-only checkpoint directory compatible with vLLM tokenizer loading."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: prepare_model_for_vllm.py <model_path> <runtime_dir>")
    src = Path(sys.argv[1]).expanduser().resolve()
    runtime_dir = Path(sys.argv[2]).expanduser().resolve()
    tokenizer_config = src / "tokenizer_config.json"

    if not src.is_dir() or not tokenizer_config.is_file():
        print(src)
        return

    cfg = json.loads(tokenizer_config.read_text(encoding="utf-8"))
    extra_special_tokens = cfg.get("extra_special_tokens")
    if not isinstance(extra_special_tokens, list):
        print(src)
        return

    digest = hashlib.sha1(str(src).encode("utf-8")).hexdigest()[:10]
    dst = runtime_dir / f"{src.name}-tokenizer-normalized-{digest}"
    dst.mkdir(parents=True, exist_ok=True)

    for item in src.iterdir():
        if item.name == "tokenizer_config.json":
            continue
        target = dst / item.name
        if target.exists() or target.is_symlink():
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)
            else:
                target.unlink()
        os.symlink(item, target, target_is_directory=item.is_dir())

    mapping: dict[str, str] = {}
    for token in extra_special_tokens:
        key = str(token).strip("<|>").replace("|", "_")
        key = (key[:-4] + "_token") if key.endswith("_pad") else (key + "_token")
        mapping[key] = token

    cfg["extra_special_tokens"] = mapping
    (dst / "tokenizer_config.json").write_text(
        json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(dst)


if __name__ == "__main__":
    main()
