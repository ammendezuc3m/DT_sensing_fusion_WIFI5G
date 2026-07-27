#!/usr/bin/env python3
"""Decode event-window CF32 captures produced by alb_bf_rtcsi_tdd."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import time
from pathlib import Path

import numpy as np

from .rtcsi_phy import (
    ROUND_CODE_MODULUS,
    estimate_frame,
    estimate_to_json,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--cf32", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--direction", choices=("ab", "ba"), required=True)
    parser.add_argument("--detector-metric", type=float, default=0.25)
    parser.add_argument(
        "--round-index-source",
        choices=("capture", "decoded"),
        default="capture",
    )
    parser.add_argument("--maximum-round-code-error", type=float, default=None)
    parser.add_argument(
        "--infer-round-offset",
        action="store_true",
        help=(
            "Infer one robust decoded-to-capture round offset from reliable "
            "round codes, then assign every preamble-valid capture by timing."
        ),
    )
    parser.add_argument("--expected-rounds", type=int, default=None)
    args = parser.parse_args()
    if args.infer_round_offset and args.maximum_round_code_error is None:
        parser.error(
            "--infer-round-offset requires --maximum-round-code-error"
        )
    rows = [
        json.loads(line)
        for line in args.metadata.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    samples = np.memmap(args.cf32, dtype=np.complex64, mode="r")
    candidates = []
    for capture in rows:
        offset = int(capture["cf32_offset_complex"])
        count = int(capture["capture_samples"])
        estimate = estimate_frame(
            np.asarray(samples[offset : offset + count]),
            minimum_metric=args.detector_metric,
        )
        if estimate is not None:
            candidates.append((capture, estimate))

    inferred_offset = None
    offset_support = 0
    offset_evidence = 0
    offset_dominance = None
    if args.infer_round_offset:
        reliable_offsets = [
            (
                estimate.round_index - int(capture["round_index"])
            )
            % ROUND_CODE_MODULUS
            for capture, estimate in candidates
            if estimate.round_code_error_rad
            <= args.maximum_round_code_error
        ]
        offset_evidence = len(reliable_offsets)
        if len(reliable_offsets) < 5:
            raise RuntimeError(
                "cannot infer round offset: fewer than five reliable codes"
            )
        inferred_offset, offset_support = Counter(
            reliable_offsets
        ).most_common(1)[0]
        offset_dominance = offset_support / offset_evidence
        if offset_dominance < 0.80:
            raise RuntimeError(
                "cannot infer round offset: modal support below 80%"
            )

    decoded_rows = []
    for capture, estimate in candidates:
        capture_round = int(capture["round_index"])
        code_verified = (
            args.maximum_round_code_error is not None
            and estimate.round_code_error_rad
            <= args.maximum_round_code_error
        )
        if inferred_offset is not None:
            assigned_round = (
                capture_round + inferred_offset
            ) % ROUND_CODE_MODULUS
            code_verified = (
                code_verified and estimate.round_index == assigned_round
            )
        elif (
            args.maximum_round_code_error is not None
            and not code_verified
        ):
            continue
        elif args.round_index_source == "decoded":
            assigned_round = estimate.round_index
        else:
            assigned_round = capture_round
        if (
            args.expected_rounds is not None
            and assigned_round >= args.expected_rounds
        ):
            continue
        row = estimate_to_json(
            estimate,
            direction=args.direction,
            frame_device_time_s=float(capture["event_device_time_s"]),
            observed_unix_ns=time.time_ns(),
        )
        row.update(
            {
                "decoded_round_code": estimate.round_index,
                "capture_round_index": capture_round,
                "round_index": assigned_round,
                "round_code_verified": code_verified,
                "round_index_inferred": inferred_offset is not None,
                "round_offset": inferred_offset,
                "cpp_capture_schema": capture["schema"],
            }
        )
        decoded_rows.append(row)

    with args.output.open("w", encoding="utf-8") as output:
        for row in decoded_rows:
            output.write(json.dumps(row, separators=(",", ":")) + "\n")
    print(
        json.dumps(
            {
                "capture_rows": len(rows),
                "preamble_valid_rows": len(candidates),
                "decoded_rows": len(decoded_rows),
                "decode_percent": (
                    100.0 * len(decoded_rows) / len(rows) if rows else 0.0
                ),
                "round_offset": inferred_offset,
                "offset_evidence": offset_evidence,
                "offset_support": offset_support,
                "offset_dominance": offset_dominance,
                "round_code_verified_rows": sum(
                    bool(row["round_code_verified"])
                    for row in decoded_rows
                ),
            }
        )
    )
    return 0 if decoded_rows else 3


if __name__ == "__main__":
    raise SystemExit(main())
