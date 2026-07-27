#!/usr/bin/env python3
"""Select one intact BF-like CSI record per packet counter.

This is an offline experimental utility. It does not participate in the RX,
TX, CMake build, or beacon campaign framework.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


CSI_ELEMENTS = 8 * 52
COMPLEX64_BYTES = 8
CSI_BYTES_PER_FRAME = CSI_ELEMENTS * COMPLEX64_BYTES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-jsonl", type=Path, required=True)
    parser.add_argument("--input-cf32", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-cf32", type=Path, required=True)
    parser.add_argument("--expected-counters", type=int, default=0)
    return parser.parse_args()


def valid_record(record: dict) -> bool:
    numeric = record.get("numeric_metadata", {})
    return (
        record.get("valid") is True
        and record.get("feature_name") == "bf_ltf_csi"
        and record.get("feature_shape") == [8, 52]
        and record.get("feature_count") == CSI_ELEMENTS
        and numeric.get("header_crc_valid") == 1.0
        and numeric.get("frame_fcs_valid") == 1.0
    )


def selection_score(record: dict) -> tuple[float, float, float]:
    numeric = record.get("numeric_metadata", {})
    return (
        float(record.get("snr_db", float("-inf"))),
        float(numeric.get("preamble_metric", float("-inf"))),
        float(numeric.get("stf_metric", float("-inf"))),
    )


def main() -> None:
    args = parse_args()
    records = [
        json.loads(line)
        for line in args.input_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw = args.input_cf32.read_bytes()
    expected_bytes = len(records) * CSI_BYTES_PER_FRAME
    if len(raw) != expected_bytes:
        raise SystemExit(
            f"JSONL/CF32 mismatch: {len(records)} records require "
            f"{expected_bytes} bytes, got {len(raw)}"
        )

    selected: dict[tuple[int, int, int, int], tuple[int, dict]] = {}
    copy_counts: dict[tuple[int, int, int, int], int] = {}
    for index, record in enumerate(records):
        if not valid_record(record):
            continue
        key = (
            int(record["experiment_id"]),
            int(record["session_id"]),
            int(record["transmitter_id"]),
            int(record["packet_counter"]),
        )
        copy_counts[key] = copy_counts.get(key, 0) + 1
        previous = selected.get(key)
        if previous is None or selection_score(record) > selection_score(previous[1]):
            selected[key] = (index, record)

    ordered = sorted(selected.items(), key=lambda item: item[0])
    counters = [key[3] for key, _ in ordered]
    if args.expected_counters:
        expected = set(range(args.expected_counters))
        missing = sorted(expected.difference(counters))
        unexpected = sorted(set(counters).difference(expected))
        if missing or unexpected:
            raise SystemExit(
                f"counter coverage failed: missing={missing}, unexpected={unexpected}"
            )

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    args.output_cf32.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as json_output, args.output_cf32.open(
        "wb"
    ) as raw_output:
        for key, (source_index, record) in ordered:
            record = dict(record)
            numeric = dict(record.get("numeric_metadata", {}))
            numeric["redundant_valid_copies"] = float(copy_counts[key])
            numeric["selected_source_row"] = float(source_index)
            record["numeric_metadata"] = numeric
            json_output.write(json.dumps(record, separators=(",", ":")) + "\n")
            begin = source_index * CSI_BYTES_PER_FRAME
            raw_output.write(raw[begin : begin + CSI_BYTES_PER_FRAME])

    print(f"input_records={len(records)}")
    print(f"selected_records={len(ordered)}")
    print(f"counters={counters}")
    print(f"output_cf32_bytes={args.output_cf32.stat().st_size}")


if __name__ == "__main__":
    main()
