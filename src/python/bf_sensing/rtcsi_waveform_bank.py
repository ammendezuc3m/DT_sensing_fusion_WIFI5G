#!/usr/bin/env python3
"""Generate a fixed-size BF-like RTCSI waveform bank for the C++ TDD runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .rtcsi_phy import FRAME_SAMPLES, build_rtcsi_waveform


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--num-rounds", type=int, required=True)
    parser.add_argument("--experiment-id", type=int, required=True)
    parser.add_argument("--freq", type=float, default=2.462e9)
    parser.add_argument("--rate", type=float, default=20e6)
    parser.add_argument("--bandwidth", type=float, default=20e6)
    parser.add_argument("--tx-gain", type=float, default=76.0)
    parser.add_argument("--amplitude", type=float, default=0.68)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        for counter in range(args.num_rounds):
            frame = build_rtcsi_waveform(
                round_index=counter,
                experiment_id=args.experiment_id,
                session_id=1,
                transmitter_id=1,
                receiver_group_id=0,
                center_frequency_hz=args.freq,
                sample_rate_hz=args.rate,
                bandwidth_hz=args.bandwidth,
                tx_gain_db=args.tx_gain,
                amplitude=args.amplitude,
            )
            if frame.size != FRAME_SAMPLES:
                raise RuntimeError("unexpected RTCSI frame length")
            output.write(np.asarray(frame, np.complex64).tobytes())
    args.metadata.write_text(
        json.dumps(
            {
                "schema": "alb_bf_rtcsi_waveform_bank_v1",
                "num_rounds": args.num_rounds,
                "frame_samples": FRAME_SAMPLES,
                "experiment_id": args.experiment_id,
                "dtype": "complex64",
                "order": "round_major",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
