#!/usr/bin/env python3
"""Record a low-uncertainty realtime/monotonic clock anchor on the RX host."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path


def sample_anchor(samples: int = 32) -> dict:
    candidates = []
    for _ in range(samples):
        before = time.monotonic_ns()
        unix_ns = time.time_ns()
        after = time.monotonic_ns()
        candidates.append((after - before, (before + after) // 2, unix_ns))
    uncertainty, monotonic_ns, unix_ns = min(candidates)
    return {
        "schema": "rx_host_clock_anchor_v1",
        "host": os.uname().nodename,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "monotonic_ns": monotonic_ns,
        "unix_ns": unix_ns,
        "unix_minus_monotonic_ns": unix_ns - monotonic_ns,
        "sampling_uncertainty_ns": uncertainty,
        "samples_considered": samples,
        "semantics": (
            "CLOCK_REALTIME sampled between two CLOCK_MONOTONIC reads; "
            "within one host use monotonic time; across receiver hosts convert "
            "events with that host's anchor and pair by Unix time"
        ),
    }


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        prefix=path.name + ".",
        suffix=".tmp",
        delete=False,
    ) as target:
        json.dump(payload, target, indent=2, sort_keys=True)
        target.write("\n")
        temporary = Path(target.name)
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    payload = sample_anchor(args.samples)
    atomic_json(args.output, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
