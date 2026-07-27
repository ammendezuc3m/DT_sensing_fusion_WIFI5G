#!/usr/bin/env python3
"""Follow a live BF-like FeatureFrame JSONL and emit motion decisions."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
import sys
import time
from collections import deque
from pathlib import Path

from .doppler_motion import (
    DopplerConfig,
    METRIC_NAMES,
    analyze_window,
    load_calibration,
    packet_from_json_object,
)
from .time_doppler import (
    TimeDopplerConfig,
    analyze_time_doppler,
    compact_spectrum_line,
)


def apply_decision_metric(decision: dict, metric_name: str | None) -> dict:
    """Select the live state metric without discarding aggregate diagnostics."""
    if decision.get("instant_decision") == "INVALID":
        decision["decision_metric"] = metric_name or "aggregate_maximum"
        decision["decision_score_db"] = None
        return decision
    decision["aggregate_instant_decision"] = decision["instant_decision"]
    decision["aggregate_motion_score_db"] = decision.get("motion_score_db")
    if metric_name is None:
        decision["decision_metric"] = "aggregate_maximum"
        decision["decision_score_db"] = decision.get("motion_score_db")
        return decision
    margin = float(decision["metric_margins_db"][metric_name])
    decision["decision_metric"] = metric_name
    decision["decision_score_db"] = margin
    decision["instant_decision"] = "MOTION" if margin > 0.0 else "NO_MOTION"
    return decision


def compact_line(decision: dict) -> str:
    """Human-readable live status while the full decision stays in JSONL."""
    time_s = float(decision["end_counter"]) * float(decision["period_ms"]) / 1000.0
    loss_percent = 100.0 * float(decision["missing_fraction"])
    if decision.get("valid") is not True:
        return (
            f"DOPPLER | t={time_s:6.2f}s | INVALID   | "
            f"state={decision['decision']:<9} | "
            f"rx={decision['received_packets']:3d}/{decision['expected_packets']} | "
            f"loss={loss_percent:5.1f}%"
        )
    score = float(decision["decision_score_db"])
    peak = float(decision["peak_doppler_hz"])
    return (
        f"DOPPLER | t={time_s:6.2f}s | "
        f"instant={decision['instant_decision']:<9} | "
        f"state={decision['decision']:<9} | score={score:+6.2f} dB | "
        f"peak={peak:5.2f} Hz | loss={loss_percent:5.1f}%"
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output-decisions", type=Path, required=True)
    parser.add_argument("--period-ms", type=float, default=10.0)
    parser.add_argument("--window-packets", type=int, default=128)
    parser.add_argument("--hop-packets", type=int, default=25)
    parser.add_argument("--minimum-doppler-hz", type=float, default=1.0)
    parser.add_argument("--maximum-doppler-hz", type=float, default=40.0)
    parser.add_argument("--maximum-missing-fraction", type=float, default=0.20)
    parser.add_argument("--required-consecutive", type=int, default=2)
    parser.add_argument(
        "--decision-metric",
        choices=METRIC_NAMES,
        help=(
            "Use one calibrated observable for the live state. The other "
            "observables remain available as diagnostics in the JSONL."
        ),
    )
    parser.add_argument(
        "--display",
        choices=("json", "compact"),
        default="json",
        help="Format written to stdout; output-decisions is always full JSONL.",
    )
    parser.add_argument("--output-spectrogram", type=Path)
    parser.add_argument(
        "--spectrum-every",
        type=int,
        default=4,
        help="Show one terminal spectrum every N Doppler decisions; 0 disables it.",
    )
    parser.add_argument("--poll-ms", type=float, default=50.0)
    parser.add_argument("--duration-s", type=float)
    parser.add_argument(
        "--stop-when-idle-s",
        type=float,
        help="Stop after this many seconds without a new packet (after the first one)",
    )
    parser.add_argument("--truncate-output", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    if args.required_consecutive < 1:
        raise SystemExit("--required-consecutive must be positive")
    if args.spectrum_every < 0:
        raise SystemExit("--spectrum-every must be non-negative")
    config = DopplerConfig(
        period_ms=args.period_ms,
        window_packets=args.window_packets,
        hop_packets=args.hop_packets,
        minimum_doppler_hz=args.minimum_doppler_hz,
        maximum_doppler_hz=args.maximum_doppler_hz,
        maximum_missing_fraction=args.maximum_missing_fraction,
    )
    config.validate()
    calibration = load_calibration(args.calibration)
    spectrum_config = TimeDopplerConfig(
        period_ms=args.period_ms,
        window_packets=args.window_packets,
    )
    spectrum_config.validate()
    args.output_decisions.parent.mkdir(parents=True, exist_ok=True)
    if args.output_spectrogram is not None:
        args.output_spectrogram.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if args.truncate_output else "a"
    deadline = time.monotonic() + args.duration_s if args.duration_s else None
    packets = deque(maxlen=config.window_packets * 2)
    last_window_end = None
    last_packet_monotonic = None
    state = "NO_MOTION"
    motion_streak = 0
    no_motion_streak = 0
    emitted = 0
    valid_emitted = 0
    motion_emitted = 0

    while not args.input.exists():
        if deadline is not None and time.monotonic() >= deadline:
            raise SystemExit(f"Timed out waiting for {args.input}")
        time.sleep(args.poll_ms / 1000.0)

    with ExitStack() as stack:
        source = stack.enter_context(args.input.open("r", encoding="utf-8"))
        target = stack.enter_context(args.output_decisions.open(mode, encoding="utf-8"))
        spectrum_target = (
            stack.enter_context(args.output_spectrogram.open(mode, encoding="utf-8"))
            if args.output_spectrogram is not None
            else None
        )
        while True:
            line = source.readline()
            if not line:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if (
                    args.stop_when_idle_s is not None
                    and last_packet_monotonic is not None
                    and time.monotonic() - last_packet_monotonic
                    >= args.stop_when_idle_s
                ):
                    break
                time.sleep(args.poll_ms / 1000.0)
                continue
            try:
                packet = packet_from_json_object(json.loads(line))
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                print(f"Skipping malformed live row: {error}", file=sys.stderr)
                continue
            if packet is None:
                continue
            last_packet_monotonic = time.monotonic()
            packets.append(packet)
            window_end = packet.packet_counter
            window_start = window_end - config.window_packets + 1
            if window_start < 0:
                continue
            if last_window_end is not None and window_end - last_window_end < config.hop_packets:
                continue
            decision = analyze_window(list(packets), window_start, config, calibration)
            spectrum = analyze_time_doppler(
                list(packets), window_end, spectrum_config
            )
            last_window_end = window_end
            apply_decision_metric(decision, args.decision_metric)
            instant = decision["instant_decision"]
            if instant == "MOTION":
                motion_streak += 1
                no_motion_streak = 0
                if motion_streak >= args.required_consecutive:
                    state = "MOTION"
            elif instant == "NO_MOTION":
                no_motion_streak += 1
                motion_streak = 0
                if no_motion_streak >= args.required_consecutive:
                    state = "NO_MOTION"
            else:
                # Invalid windows must break consecutiveness. Keeping the
                # confirmed state avoids inventing a state transition from
                # missing data, but positives separated by a gap no longer
                # accumulate into a false confirmed MOTION.
                motion_streak = 0
                no_motion_streak = 0
            decision.update(
                {
                    "decision": state,
                    "motion_streak": motion_streak,
                    "no_motion_streak": no_motion_streak,
                    "required_consecutive": args.required_consecutive,
                    "emitted_unix_ns": time.time_ns(),
                }
            )
            encoded = json.dumps(decision, sort_keys=True)
            target.write(encoded + "\n")
            target.flush()
            os.fsync(target.fileno())
            if spectrum_target is not None:
                spectrum_target.write(json.dumps(spectrum, sort_keys=True) + "\n")
                spectrum_target.flush()
            emitted += 1
            if decision.get("valid") is True:
                valid_emitted += 1
            if instant == "MOTION":
                motion_emitted += 1
            displayed = compact_line(decision) if args.display == "compact" else encoded
            print(displayed, flush=True)
            if (
                args.display == "compact"
                and args.spectrum_every > 0
                and emitted % args.spectrum_every == 0
            ):
                print(compact_spectrum_line(spectrum), flush=True)
    print(
        "DOPPLER SUMMARY | "
        f"windows={emitted} | valid={valid_emitted} | "
        f"instant_motion={motion_emitted} | final_state={state}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
