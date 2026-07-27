#!/usr/bin/env python3
"""Generate a time-Doppler spectrogram JSONL from an existing BF capture."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .doppler_motion import iter_jsonl_packets, write_jsonl
from .time_doppler import TimeDopplerConfig, analyze_time_doppler


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--period-ms", type=float, default=10.0)
    parser.add_argument("--window-packets", type=int, default=128)
    parser.add_argument("--hop-packets", type=int, default=25)
    parser.add_argument("--minimum-received-fraction", type=float, default=0.55)
    return parser.parse_args()


def main() -> int:
    args = arguments()
    if args.hop_packets < 1:
        raise ValueError("--hop-packets must be positive")
    config = TimeDopplerConfig(
        period_ms=args.period_ms,
        window_packets=args.window_packets,
        minimum_received_fraction=args.minimum_received_fraction,
    )
    config.validate()
    packets = list(iter_jsonl_packets(args.input))
    if not packets:
        raise ValueError(f"No BF-like CSI packets found in {args.input}")
    first = min(packet.packet_counter for packet in packets)
    last = max(packet.packet_counter for packet in packets)
    first_end = first + config.window_packets - 1
    rows = (
        analyze_time_doppler(packets, end_counter, config)
        for end_counter in range(first_end, last + 1, args.hop_packets)
    )
    written_rows = list(rows)
    write_jsonl(args.output, written_rows)
    summary = {
        "packets": len(packets),
        "windows": len(written_rows),
        "valid": sum(row.get("valid") is True for row in written_rows),
        "quality_high": sum(row.get("quality") == "HIGH" for row in written_rows),
        "quality_medium": sum(
            row.get("quality") == "MEDIUM" for row in written_rows
        ),
        "quality_low": sum(row.get("quality") == "LOW" for row in written_rows),
        "invalid": sum(row.get("valid") is not True for row in written_rows),
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
