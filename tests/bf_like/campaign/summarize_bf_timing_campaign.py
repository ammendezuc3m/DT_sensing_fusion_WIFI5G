#!/usr/bin/env python3
"""Summarize BF-like recovery, integrity and operational timing per run."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any


CSI_ELEMENTS = 8 * 52
CSI_BYTES_PER_FRAME = CSI_ELEMENTS * 8
TIMING_FIELDS = {
    "queue_wait": ("block-timings.jsonl", "queue_wait_us"),
    "block_processing": ("block-timings.jsonl", "processing_us"),
    "block_total": ("block-timings.jsonl", "block_total_us"),
    "json_write": ("frame-timings.jsonl", "json_write_us"),
    "csi_write": ("frame-timings.jsonl", "csi_write_us"),
    "output_total": ("frame-timings.jsonl", "output_total_us"),
    "block_to_json": ("frame-timings.jsonl", "block_received_to_json_us"),
    "block_to_csi": ("frame-timings.jsonl", "block_received_to_csi_us"),
    "packet_start_to_json": ("frame-timings.jsonl", "packet_start_to_json_us"),
    "packet_start_to_csi": ("frame-timings.jsonl", "packet_start_to_csi_us"),
    "packet_end_to_json": ("frame-timings.jsonl", "packet_end_to_json_us"),
    "packet_end_to_csi": ("frame-timings.jsonl", "packet_end_to_csi_us"),
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], int, bool]:
    try:
        raw = path.read_bytes()
    except OSError:
        return [], 0, False
    rows: list[dict[str, Any]] = []
    invalid = 0
    for line in raw.splitlines():
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if isinstance(value, dict):
            rows.append(value)
        else:
            invalid += 1
    return rows, invalid, not raw or raw.endswith(b"\n")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)]


def add_stats(row: dict[str, Any], prefix: str, values: list[float]) -> None:
    row[f"{prefix}_mean_us"] = statistics.fmean(values) if values else None
    row[f"{prefix}_median_us"] = percentile(values, 0.50)
    row[f"{prefix}_p95_us"] = percentile(values, 0.95)
    row[f"{prefix}_p99_us"] = percentile(values, 0.99)
    row[f"{prefix}_max_us"] = max(values) if values else None


def summarize_run(run_dir: Path, plan: dict[str, Any]) -> dict[str, Any]:
    features, invalid, complete = load_jsonl(run_dir / "rx_bf" / "features.jsonl")
    counters = [
        int(item["packet_counter"])
        for item in features
        if isinstance(item.get("packet_counter"), int)
    ]
    expected = int(plan["num_packets"])
    repetitions = int(plan["repetitions"])
    expected_transmissions = expected * repetitions
    unique = set(counters)
    missing = sorted(set(range(expected)).difference(unique))
    csi_path = run_dir / "rx_bf" / "csi.cf32"
    csi_bytes = csi_path.stat().st_size if csi_path.is_file() else None
    row: dict[str, Any] = {
        "label": plan["label"],
        "experiment_id": plan["experiment_id"],
        "detector_threshold": plan["detector_threshold"],
        "period_ms": plan["period_ms"],
        "requested_unique_packets": expected,
        "repetitions": repetitions,
        "transmitted_frames": expected_transmissions,
        "received_valid_frames": len(features),
        "raw_reception_percent": 100.0 * len(features) / expected_transmissions,
        "unique_packet_counters": len(unique),
        "unique_recovery_percent": 100.0 * len(unique) / expected,
        "missing_packet_count": len(missing),
        "missing_packet_counters": ",".join(map(str, missing)),
        "invalid_json_lines": invalid,
        "feature_jsonl_complete": complete,
        "csi_bytes": csi_bytes,
        "expected_csi_bytes": len(features) * CSI_BYTES_PER_FRAME,
        "jsonl_cf32_closure_ok": csi_bytes == len(features) * CSI_BYTES_PER_FRAME,
        "frame_timing_rows": 0,
        "block_timing_rows": 0,
        "rx_exit_code": plan.get("rx_exit_code"),
        "tx_exit_codes": ",".join(map(str, plan.get("tx_exit_codes", []))),
        "run_dir": str(run_dir),
    }
    cache: dict[str, list[dict[str, Any]]] = {}
    for prefix, (filename, field) in TIMING_FIELDS.items():
        if filename not in cache:
            cache[filename] = load_jsonl(run_dir / "rx_bf" / filename)[0]
        values = [
            float(item[field])
            for item in cache[filename]
            if isinstance(item.get(field), (int, float))
            and not isinstance(item.get(field), bool)
        ]
        add_stats(row, prefix, values)
    row["frame_timing_rows"] = len(cache.get("frame-timings.jsonl", []))
    row["block_timing_rows"] = len(cache.get("block-timings.jsonl", []))
    return row


def main() -> int:
    args = arguments()
    rows: list[dict[str, Any]] = []
    for plan_path in sorted((args.campaign_dir / "runs").glob("*/run-plan.json")):
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        rows.append(summarize_run(plan_path.parent, plan))
    output = args.output or args.campaign_dir / "bf_timing_runs.csv"
    fields: list[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    with output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
