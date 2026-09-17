#!/usr/bin/env python3
"""Build a per-run CSV for an ALB HE NDP-like 20/40 MHz campaign."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any, Iterable


CSI_TONES_BY_BANDWIDTH = {20: 122, 40: 242}
TIMING_FIELDS = {
    "queue_wait": ("block-timings.jsonl", "queue_wait_us"),
    "block_processing": ("block-timings.jsonl", "processing_us"),
    "block_total": ("block-timings.jsonl", "block_total_us"),
    "json_write": ("frame-timings.jsonl", "json_write_us"),
    "csi_write": ("frame-timings.jsonl", "csi_write_us"),
    "output_total": ("frame-timings.jsonl", "output_total_us"),
    "block_to_json": ("frame-timings.jsonl", "block_received_to_json_us"),
    "packet_start_to_json": ("frame-timings.jsonl", "packet_start_to_json_us"),
    "packet_end_to_json": ("frame-timings.jsonl", "packet_end_to_json_us"),
    "packet_end_to_csi": ("frame-timings.jsonl", "packet_end_to_csi_us"),
}
RX_STAT_LABELS = {
    "Bloques RX": "rx_blocks",
    "Muestras RX": "rx_samples",
    "Overflows": "overflows",
    "Timeouts": "timeouts",
    "Discontinuidades": "discontinuities",
    "Cola máxima": "max_queue",
    "Candidatos": "candidates",
    "Sincronizados": "synchronized",
    "Decodificados": "decoded",
    "Publicados": "published",
    "Guardados JSONL": "saved_jsonl",
}


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("campaign_dir", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8", errors="replace") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield value


def jsonl_integrity(path: Path) -> tuple[int, int, bool]:
    if not path.is_file():
        return 0, 0, False
    raw = path.read_bytes()
    valid = 0
    invalid = 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            valid += int(isinstance(json.loads(line), dict))
        except json.JSONDecodeError:
            invalid += 1
    return valid, invalid, not raw or raw.endswith(b"\n")


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, math.ceil(len(ordered) * fraction) - 1)
    return ordered[index]


def add_stats(row: dict[str, Any], prefix: str, values: list[float]) -> None:
    row[f"{prefix}_mean_us"] = statistics.fmean(values) if values else None
    row[f"{prefix}_median_us"] = percentile(values, 0.50)
    row[f"{prefix}_p95_us"] = percentile(values, 0.95)
    row[f"{prefix}_p99_us"] = percentile(values, 0.99)
    row[f"{prefix}_max_us"] = max(values) if values else None


def parse_rx_stats(path: Path) -> dict[str, int]:
    stats: dict[str, int] = {}
    if not path.is_file():
        return stats
    text = path.read_text(encoding="utf-8", errors="replace")
    for label, field in RX_STAT_LABELS.items():
        matches = re.findall(rf"^{re.escape(label)}\s*:\s*(\d+)\s*$", text, re.M)
        if matches:
            stats[field] = int(matches[-1])
    return stats


def summarize_run(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    framework_plan_path = run_dir / ".control/plan.json"
    framework_plan = (
        json.loads(framework_plan_path.read_text(encoding="utf-8"))
        if framework_plan_path.is_file()
        else {}
    )
    framework_state_path = run_dir / ".control/state.json"
    framework_state = (
        json.loads(framework_state_path.read_text(encoding="utf-8"))
        if framework_state_path.is_file()
        else {}
    )
    canonical = bool(manifest or framework_plan)
    result_path = run_dir / "result.json"
    result = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if result_path.is_file()
        else {}
    )
    plan_path = run_dir / "run-plan.json"
    plan = (
        json.loads(plan_path.read_text(encoding="utf-8"))
        if plan_path.is_file()
        else {}
    )
    parameters = manifest.get(
        "parameters", framework_plan.get("parameters", {})
    )
    rx_dir = run_dir / ("rx_wifi" if canonical else "rx")
    tx_dir = run_dir / ("tx_wifi" if canonical else "tx")
    feature_path = rx_dir / "features.jsonl"
    feature_rows, invalid_lines, feature_complete = jsonl_integrity(feature_path)
    counters: list[int] = []
    feature_shapes: list[list[int]] = []
    snr: list[float] = []
    cfo: list[float] = []
    power: list[float] = []
    for item in iter_jsonl(feature_path):
        if isinstance(item.get("packet_counter"), int):
            counters.append(item["packet_counter"])
        shape = item.get("feature_shape")
        if (
            isinstance(shape, list)
            and len(shape) == 2
            and all(isinstance(value, int) for value in shape)
        ):
            feature_shapes.append(shape)
        for key, target in (("snr_db", snr), ("cfo_hz", cfo), ("power_dbfs", power)):
            value = item.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                target.append(float(value))

    requested = int(
        result.get(
            "requested_packets",
            plan.get("num_packets", parameters.get("num_packets", 0)),
        )
    )
    expected = set(range(requested))
    unique = set(counters)
    received_expected = expected.intersection(unique)
    missing = sorted(expected.difference(unique))
    csi_path = rx_dir / ("csi.cf32" if canonical else "he_ltf_csi.cf32")
    csi_bytes = csi_path.stat().st_size if csi_path.is_file() else 0
    tx_state_path = tx_dir / ("state.json" if canonical else "tx-state.json")
    tx_state = (
        json.loads(tx_state_path.read_text(encoding="utf-8"))
        if tx_state_path.is_file()
        else {}
    )
    async_counts = tx_state.get("async_event_counts", {})
    bandwidth_mhz = int(
        parameters.get(
            "bf_bandwidth_mhz",
            tx_state.get("bandwidth_hz", 40_000_000) / 1_000_000,
        )
    )
    expected_shape = [8, CSI_TONES_BY_BANDWIDTH[bandwidth_mhz]]
    feature_shape = feature_shapes[0] if feature_shapes else expected_shape
    csi_bytes_per_frame = math.prod(feature_shape) * 8
    consistent_feature_shapes = all(
        shape == feature_shape for shape in feature_shapes
    )
    row: dict[str, Any] = {
        "label": result.get(
            "label", plan.get("label", parameters.get("label", run_dir.name))
        ),
        "started_utc": result.get("started_utc", framework_state.get("created_at")),
        "finished_utc": result.get("finished_utc", framework_state.get("updated_at")),
        "experiment_id": result.get(
            "experiment_id",
            plan.get("experiment_id", counters and next(iter_jsonl(feature_path)).get("experiment_id")),
        ),
        "session_id": result.get(
            "session_id",
            plan.get("session_id", counters and next(iter_jsonl(feature_path)).get("session_id")),
        ),
        "detector_threshold": result.get(
            "detector_threshold",
            plan.get("detector_threshold", parameters.get("bf_detector_threshold")),
        ),
        "period_ms": result.get(
            "period_ms", plan.get("period_ms", parameters.get("bf_period_ms"))
        ),
        "rx_gain_db": result.get(
            "rx_gain_db", plan.get("rx_gain_db", parameters.get("bf_rx_gain_db"))
        ),
        "tx_gain_db": result.get(
            "tx_gain_db", plan.get("tx_gain_db", parameters.get("bf_tx_gain_db"))
        ),
        "tx_amplitude": result.get(
            "amplitude", plan.get("amplitude", parameters.get("bf_tx_amplitude"))
        ),
        "tx_strategy": result.get(
            "tx_strategy", plan.get("tx_strategy", tx_state.get("tx_strategy"))
        ),
        "requested_packets": requested,
        "received_valid_frames": feature_rows,
        "unique_expected_counters": len(received_expected),
        "reception_percent": 100.0 * len(received_expected) / requested if requested else 0.0,
        "accepted": result.get(
            "accepted",
            manifest.get("state", framework_state.get("state")) == "COMPLETE",
        ),
        "missing_packet_count": len(missing),
        "missing_packet_counters": ",".join(map(str, missing)),
        "unexpected_packet_counters": ",".join(map(str, sorted(unique - expected))),
        "duplicate_counter_count": len(counters) - len(unique),
        "invalid_json_lines": invalid_lines,
        "feature_jsonl_complete": feature_complete,
        "csi_shape_per_frame": "x".join(map(str, feature_shape)),
        "csi_bytes": csi_bytes,
        "expected_csi_bytes": feature_rows * csi_bytes_per_frame,
        "jsonl_cf32_closure_ok": (
            consistent_feature_shapes
            and feature_shape == expected_shape
            and csi_bytes == feature_rows * csi_bytes_per_frame
        ),
        "tx_exit_code": result.get(
            "tx_exit_code",
            framework_state.get("processes", {}).get("tx_wifi", {}).get("exit_code"),
        ),
        "rx_exit_code": result.get(
            "rx_exit_code",
            framework_state.get("processes", {}).get("rx_wifi", {}).get("exit_code"),
        ),
        "tx_sent_packets": tx_state.get("sent_packets"),
        "tx_zero_sends": tx_state.get("total_zero_sends"),
        "tx_async_events": json.dumps(async_counts, sort_keys=True),
        "run_dir": str(run_dir),
    }
    for prefix, values in (("snr_db", snr), ("cfo_hz", cfo), ("power_dbfs", power)):
        row[f"{prefix}_mean"] = statistics.fmean(values) if values else None
        row[f"{prefix}_std"] = statistics.pstdev(values) if len(values) > 1 else (0.0 if values else None)
        row[f"{prefix}_min"] = min(values) if values else None
        row[f"{prefix}_max"] = max(values) if values else None

    timing_cache: dict[str, list[dict[str, Any]]] = {}
    for prefix, (filename, field) in TIMING_FIELDS.items():
        if filename not in timing_cache:
            timing_cache[filename] = list(iter_jsonl(rx_dir / filename))
        values = [
            float(item[field])
            for item in timing_cache[filename]
            if isinstance(item.get(field), (int, float))
            and not isinstance(item.get(field), bool)
        ]
        add_stats(row, prefix, values)
    row["frame_timing_rows"] = len(timing_cache.get("frame-timings.jsonl", []))
    row["block_timing_rows"] = len(timing_cache.get("block-timings.jsonl", []))
    row.update(parse_rx_stats(rx_dir / "process.log"))
    return row


def main() -> int:
    args = arguments()
    references = sorted((args.campaign_dir / "runs").glob("run-*.json"))
    if references:
        run_dirs = [
            Path(json.loads(path.read_text(encoding="utf-8"))["run_dir"])
            for path in references
        ]
    else:
        run_dirs = sorted(
            path.parent
            for path in (args.campaign_dir / "runs").glob("*/run-plan.json")
        )
    rows = [summarize_run(run_dir) for run_dir in run_dirs]
    output = args.output or args.campaign_dir / "results.csv"
    fields: list[str] = []
    for row in rows:
        fields.extend(field for field in row if field not in fields)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, delimiter=";")
        if fields:
            writer.writeheader()
            writer.writerows(rows)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
