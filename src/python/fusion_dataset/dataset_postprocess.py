#!/usr/bin/env python3
"""Normalize WiFi timestamps and build a non-destructive WiFi/5G pair index."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import statistics
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable


def read_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {error}"
                ) from error


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(
                json.dumps(row, separators=(",", ":"), allow_nan=False)
                + "\n"
            )
            count += 1
    return count


def load_anchor(path: Path) -> dict:
    anchor = json.loads(path.read_text(encoding="utf-8"))
    if anchor.get("schema") != "rx_host_clock_anchor_v1":
        raise ValueError(f"Unsupported anchor schema in {path}")
    return anchor


def timing_event_monotonic_ns(timing: dict) -> int:
    """Recover the packet-start estimate already used by the C++ timing log."""
    return int(timing["json_finished_steady_ns"]) - int(
        timing["packet_start_to_json_us"]
    ) * 1000


def normalize_wifi_rows(
    features_path: Path,
    timings_path: Path,
    anchor_path: Path,
) -> tuple[list[dict], dict]:
    anchor = load_anchor(anchor_path)
    offset = int(anchor["unix_minus_monotonic_ns"])
    by_counter: dict[int, deque[dict]] = defaultdict(deque)
    timing_count = 0
    for timing in read_jsonl(timings_path):
        by_counter[int(timing["packet_counter"])].append(timing)
        timing_count += 1
    normalized = []
    missing_timing = 0
    for row_index, feature in enumerate(read_jsonl(features_path)):
        counter = int(feature["packet_counter"])
        if not by_counter[counter]:
            missing_timing += 1
            continue
        timing = by_counter[counter].popleft()
        event_monotonic_ns = timing_event_monotonic_ns(timing)
        event_unix_ns = event_monotonic_ns + offset
        enriched = dict(feature)
        enriched.update(
            {
                "joint_dataset_schema": "joint_wifi_common_time_v1",
                "source_row_index": row_index,
                "event_monotonic_ns": event_monotonic_ns,
                "event_unix_ns": event_unix_ns,
                "timestamp_unix": event_unix_ns / 1e9,
                "timestamp_semantics": (
                    "estimated_rf_packet_start_from_block_end_host_delivery_"
                    "and_sample_offset; RX_host_CLOCK_MONOTONIC converted_"
                    "to_CLOCK_REALTIME_with_host_specific_anchor; cross_host_"
                    "accuracy_depends_on_NTP; includes_USB_host_delivery_"
                    "uncertainty"
                ),
                "clock_anchor_host": anchor.get("host"),
                "clock_anchor_schema": anchor["schema"],
                "clock_anchor_uncertainty_ns": anchor[
                    "sampling_uncertainty_ns"
                ],
            }
        )
        normalized.append(enriched)
    summary = {
        "feature_rows": row_index + 1 if "row_index" in locals() else 0,
        "timing_rows": timing_count,
        "normalized_rows": len(normalized),
        "features_without_timing": missing_timing,
        "unused_timing_rows": sum(len(rows) for rows in by_counter.values()),
    }
    return normalized, summary


def nearest_index(sorted_values: list[int], target: int) -> int | None:
    if not sorted_values:
        return None
    insertion = bisect.bisect_left(sorted_values, target)
    candidates = []
    if insertion < len(sorted_values):
        candidates.append(insertion)
    if insertion > 0:
        candidates.append(insertion - 1)
    return min(candidates, key=lambda index: abs(sorted_values[index] - target))


def build_pairs(
    wifi_rows: list[dict],
    ssb_rows: list[dict],
    *,
    run_id: str,
    position: str,
    condition: str,
    subject_id: str,
    wifi_path: Path,
    ssb_path: Path,
    maximum_delta_ms: float,
    pairing_time_field: str = "event_monotonic_ns",
) -> tuple[list[dict], dict]:
    valid_ssb = [
        (index, row)
        for index, row in enumerate(ssb_rows)
        if row.get("valid", False) and pairing_time_field in row
    ]
    valid_ssb.sort(key=lambda item: int(item[1][pairing_time_field]))
    ssb_times = [int(row[pairing_time_field]) for _, row in valid_ssb]
    maximum_delta_ns = int(round(maximum_delta_ms * 1e6))
    use_counts: dict[int, int] = defaultdict(int)
    pairs = []
    deltas_ms = []
    matched = 0
    for pair_index, wifi in enumerate(wifi_rows):
        wifi_time = int(wifi[pairing_time_field])
        nearest = nearest_index(ssb_times, wifi_time)
        ssb_source_index = None
        ssb_iteration = None
        ssb_time = None
        ssb_event_monotonic_ns = None
        ssb_event_unix_ns = None
        delta_ns = None
        valid_pair = False
        relation = None
        if nearest is not None:
            source_index, ssb = valid_ssb[nearest]
            candidate_time = int(ssb[pairing_time_field])
            candidate_delta = candidate_time - wifi_time
            if abs(candidate_delta) <= maximum_delta_ns:
                ssb_source_index = source_index
                ssb_iteration = ssb.get("iteration")
                ssb_time = candidate_time
                ssb_event_monotonic_ns = ssb.get("event_monotonic_ns")
                ssb_event_unix_ns = ssb.get("event_unix_ns")
                delta_ns = candidate_delta
                relation = (
                    "same_time"
                    if candidate_delta == 0
                    else "ssb_after"
                    if candidate_delta > 0
                    else "ssb_before"
                )
                valid_pair = True
                use_counts[source_index] += 1
                deltas_ms.append(candidate_delta / 1e6)
                matched += 1
        pairs.append(
            {
                "schema": "joint_wifi_5g_pair_v1",
                "run_id": run_id,
                "pair_index": pair_index,
                "position": position,
                "condition": condition,
                "subject_id": subject_id,
                "pairing_policy": (
                    f"nearest_valid_ssb_by_{pairing_time_field}"
                ),
                "pairing_time_field": pairing_time_field,
                "maximum_delta_ms": maximum_delta_ms,
                "valid_pair": valid_pair,
                "wifi": {
                    "path": str(wifi_path),
                    "row_index": pair_index,
                    "source_row_index": wifi.get("source_row_index"),
                    "packet_counter": wifi.get("packet_counter"),
                    "event_monotonic_ns": wifi.get("event_monotonic_ns"),
                    "event_unix_ns": wifi.get("event_unix_ns"),
                    "pairing_time_ns": wifi_time,
                },
                "ssb": {
                    "path": str(ssb_path),
                    "row_index": ssb_source_index,
                    "iteration": ssb_iteration,
                    "event_monotonic_ns": ssb_event_monotonic_ns,
                    "event_unix_ns": ssb_event_unix_ns,
                    "pairing_time_ns": ssb_time,
                },
                "delta_t_ns": delta_ns,
                "delta_t_ms": None if delta_ns is None else delta_ns / 1e6,
                "temporal_relation": relation,
            }
        )
    reused_rows = sum(count > 1 for count in use_counts.values())
    summary = {
        "wifi_rows": len(wifi_rows),
        "ssb_rows": len(ssb_rows),
        "valid_ssb_rows": len(valid_ssb),
        "matched_pairs": matched,
        "unmatched_wifi_rows": len(wifi_rows) - matched,
        "pair_ratio": matched / len(wifi_rows) if wifi_rows else 0.0,
        "unique_ssb_rows_used": len(use_counts),
        "ssb_rows_reused": reused_rows,
        "pairing_time_field": pairing_time_field,
        "maximum_delta_ms": maximum_delta_ms,
        "absolute_delta_ms": summarize(abs(value) for value in deltas_ms),
        "signed_delta_ms": summarize(deltas_ms),
    }
    return pairs, summary


def summarize(values: Iterable[float]) -> dict:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p95": None,
            "max": None,
        }
    ordered = sorted(finite)
    position = 0.95 * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (
        position - lower
    )
    return {
        "count": len(finite),
        "mean": statistics.mean(finite),
        "median": statistics.median(finite),
        "p95": p95,
        "max": max(finite),
    }


def postprocess_run(
    run_dir: Path,
    *,
    maximum_delta_ms: float = 30.0,
) -> dict:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wifi_source = run_dir / "rx_wifi" / "features.jsonl"
    wifi_timings = run_dir / "rx_wifi" / "frame-timings.jsonl"
    wifi_common = run_dir / "rx_wifi" / "features-common-time.jsonl"
    ssb_source = run_dir / "rx_5g" / "hssb.jsonl"
    pairs_path = run_dir / "fusion" / "pairs.jsonl"
    wifi_anchor_path = run_dir / "clock-anchors" / "wifi-rx.json"
    nr_anchor_path = run_dir / "clock-anchors" / "5g-rx.json"
    if not wifi_anchor_path.exists():
        # Backward compatibility with captures made when both receivers ran
        # on PC3 and shared one CLOCK_MONOTONIC domain.
        wifi_anchor_path = run_dir / "clock-anchor.json"
    wifi_rows, wifi_summary = normalize_wifi_rows(
        wifi_source,
        wifi_timings,
        wifi_anchor_path,
    )
    write_jsonl(wifi_common, wifi_rows)
    ssb_rows = list(read_jsonl(ssb_source))
    pairs, pair_summary = build_pairs(
        wifi_rows,
        ssb_rows,
        run_id=manifest["run_id"],
        position=manifest["labels"]["position"],
        condition=manifest["labels"]["condition"],
        subject_id=manifest["labels"]["subject_id"],
        wifi_path=wifi_common,
        ssb_path=ssb_source,
        maximum_delta_ms=maximum_delta_ms,
        pairing_time_field="event_unix_ns",
    )
    write_jsonl(pairs_path, pairs)
    summary = {
        "schema": "joint_wifi_5g_postprocess_summary_v1",
        "run_id": manifest["run_id"],
        "pairing_clock": {
            "field": "event_unix_ns",
            "wifi_anchor": str(wifi_anchor_path),
            "nr_anchor": (
                str(nr_anchor_path) if nr_anchor_path.exists() else None
            ),
            "semantics": (
                "host-specific CLOCK_MONOTONIC event estimates converted "
                "to CLOCK_REALTIME with independent anchors; cross-host "
                "pairing accuracy depends on NTP and host/USB latency"
            ),
        },
        "wifi_timestamp_normalization": wifi_summary,
        "pairing": pair_summary,
        "outputs": {
            "wifi_common_time_jsonl": str(wifi_common),
            "pairs_jsonl": str(pairs_path),
        },
    }
    summary_path = run_dir / "fusion" / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--maximum-delta-ms", type=float, default=30.0)
    args = parser.parse_args()
    if args.maximum_delta_ms <= 0:
        parser.error("--maximum-delta-ms must be positive")
    summary = postprocess_run(
        args.run_dir,
        maximum_delta_ms=args.maximum_delta_ms,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}")
        raise SystemExit(2)
