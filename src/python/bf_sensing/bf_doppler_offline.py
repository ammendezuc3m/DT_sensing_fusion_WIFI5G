#!/usr/bin/env python3
"""Calibrate or apply the BF-like Doppler motion detector offline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .doppler_motion import (
    DopplerConfig,
    build_calibration,
    iter_jsonl_packets,
    iter_windows,
    load_calibration,
    write_json,
    write_jsonl,
)


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-decisions", type=Path, required=True)
    parser.add_argument("--period-ms", type=float, default=10.0)
    parser.add_argument("--window-packets", type=int, default=128)
    parser.add_argument("--hop-packets", type=int, default=25)
    parser.add_argument("--minimum-doppler-hz", type=float, default=1.0)
    parser.add_argument("--maximum-doppler-hz", type=float, default=40.0)
    parser.add_argument("--maximum-missing-fraction", type=float, default=0.20)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    calibrate = commands.add_parser("calibrate-empty")
    _common(calibrate)
    calibrate.add_argument("--output-calibration", type=Path, required=True)
    calibrate.add_argument("--calibration-id")
    calibrate.add_argument("--holdout-fraction", type=float, default=0.30)
    calibrate.add_argument("--threshold-sigma", type=float, default=3.0)
    calibrate.add_argument("--minimum-margin-db", type=float, default=3.0)
    analyze = commands.add_parser("analyze")
    _common(analyze)
    analyze.add_argument("--calibration", type=Path, required=True)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> DopplerConfig:
    config = DopplerConfig(
        period_ms=args.period_ms,
        window_packets=args.window_packets,
        hop_packets=args.hop_packets,
        minimum_doppler_hz=args.minimum_doppler_hz,
        maximum_doppler_hz=args.maximum_doppler_hz,
        maximum_missing_fraction=args.maximum_missing_fraction,
    )
    config.validate()
    return config


def main() -> int:
    args = arguments()
    config = config_from_args(args)
    packets = list(iter_jsonl_packets(args.input))
    if not packets:
        raise SystemExit(f"No BF-like CSI packets found in {args.input}")

    if args.command == "analyze":
        calibration = load_calibration(args.calibration)
        decisions = list(iter_windows(packets, config, calibration))
        written = write_jsonl(args.output_decisions, decisions)
        summary = {
            "packets": len(packets),
            "windows": written,
            "motion": sum(row.get("instant_decision") == "MOTION" for row in decisions),
            "no_motion": sum(
                row.get("instant_decision") == "NO_MOTION" for row in decisions
            ),
            "invalid": sum(row.get("instant_decision") == "INVALID" for row in decisions),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    if not 0.1 <= args.holdout_fraction <= 0.5:
        raise SystemExit("--holdout-fraction must be between 0.1 and 0.5")
    uncalibrated = list(iter_windows(packets, config))
    split = max(8, int(round(len(uncalibrated) * (1.0 - args.holdout_fraction))))
    if len(uncalibrated) - split < 1:
        raise SystemExit("Capture is too short for calibration plus holdout")
    calibration_id = args.calibration_id or args.input.stem
    calibration = build_calibration(
        uncalibrated[:split],
        config,
        calibration_id,
        threshold_sigma=args.threshold_sigma,
        minimum_margin_db=args.minimum_margin_db,
    )
    write_json(args.output_calibration, calibration)
    # Re-evaluate only the held-out tail; calibration windows are never scored.
    holdout_start = uncalibrated[split]["start_counter"]
    holdout_packets = [
        packet for packet in packets if packet.packet_counter >= holdout_start
    ]
    decisions = list(iter_windows(holdout_packets, config, calibration))
    written = write_jsonl(args.output_decisions, decisions)
    summary = {
        "packets": len(packets),
        "calibration_windows": calibration["window_count"],
        "holdout_windows": written,
        "holdout_motion": sum(
            row.get("instant_decision") == "MOTION" for row in decisions
        ),
        "holdout_no_motion": sum(
            row.get("instant_decision") == "NO_MOTION" for row in decisions
        ),
        "holdout_invalid": sum(
            row.get("instant_decision") == "INVALID" for row in decisions
        ),
        "calibration": str(args.output_calibration),
        "decisions": str(args.output_decisions),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
