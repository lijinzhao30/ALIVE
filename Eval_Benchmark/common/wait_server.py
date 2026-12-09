#!/usr/bin/env python3
"""Wait until the local loopback vLLM server reports the ``ours`` model."""

from __future__ import annotations

import argparse
import http.client
import json
import time


def probe_once(host: str, port: int) -> bool:
    connection = http.client.HTTPConnection(host, port, timeout=3)
    try:
        connection.request("GET", "/v1/models")
        response = connection.getresponse()
        value = json.loads(response.read().decode("utf-8"))
        return response.status == 200 and any(
            row.get("id") == "ours" for row in value.get("data", [])
        )
    except (OSError, ValueError):
        return False
    finally:
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("host must be loopback-only")
    if probe_once(args.host, args.port):
        return
    if args.timeout <= 0:
        raise SystemExit(1)
    deadline = time.monotonic() + args.timeout
    while time.monotonic() < deadline:
        time.sleep(2)
        if probe_once(args.host, args.port):
            return
    raise SystemExit("local model server did not become ready before timeout")


if __name__ == "__main__":
    main()
