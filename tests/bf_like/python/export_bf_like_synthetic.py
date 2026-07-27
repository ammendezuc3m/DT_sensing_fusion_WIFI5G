#!/usr/bin/env python3
"""Generate a deterministic SC16 capture for the C++ offline BF-like RX."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

# Allow direct execution from any working directory without requiring callers to
# preconfigure PYTHONPATH.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.python.bf_sensing.bf_like_phy import (
    BfData,
    GOLAY52_PROFILE_ID,
    GOLAY52_TRAINING_SEQUENCE_ID,
    build_bf_like_waveform,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/bf_like/test/bf_like_synthetic.sc16"),
    )
    parser.add_argument("--frames", type=int, default=4)
    parser.add_argument("--profile-id", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.frames <= 0:
        raise SystemExit("--frames must be positive")

    silence = np.zeros(12_000, dtype=np.complex64)
    pieces: list[np.ndarray] = [silence]
    for counter in range(args.frames):
        training_sequence_id = (
            GOLAY52_TRAINING_SEQUENCE_ID
            if args.profile_id == GOLAY52_PROFILE_ID
            else 1
        )
        data = BfData(
            experiment_id=1,
            session_id=1,
            transmitter_id=1,
            receiver_group_id=0,
            packet_counter=counter,
            training_sequence_id=training_sequence_id,
        )
        waveform, _, _ = build_bf_like_waveform(
            data,
            profile_id=args.profile_id,
            training_sequence_id=training_sequence_id,
        )
        pieces.extend((waveform, silence))
    capture = np.concatenate(pieces).astype(np.complex64)
    peak = float(np.max(np.abs(capture)))
    scaled = capture * (0.65 * 32767.0 / max(peak, 1e-12))
    interleaved = np.empty(capture.size * 2, dtype="<i2")
    interleaved[0::2] = np.clip(np.rint(scaled.real), -32768, 32767).astype(np.int16)
    interleaved[1::2] = np.clip(np.rint(scaled.imag), -32768, 32767).astype(np.int16)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    interleaved.tofile(args.output)
    print(f"Wrote {args.output}: {args.frames} frames, {capture.size} SC16 samples")


if __name__ == "__main__":
    main()
