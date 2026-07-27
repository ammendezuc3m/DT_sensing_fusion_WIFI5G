#!/usr/bin/env python3
"""Render a saved BF time-Doppler JSONL as an interpretable heatmap."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def interval(value: str) -> tuple[float, float]:
    try:
        start, end = (float(part) for part in value.split(":", maxsplit=1))
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError("interval must be START:END seconds") from error
    if not 0.0 <= start < end:
        raise argparse.ArgumentTypeError("interval must satisfy 0 <= START < END")
    return start, end


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--motion-interval",
        type=interval,
        action="append",
        default=[],
        help="Optional known movement interval START:END seconds; repeatable.",
    )
    parser.add_argument("--title", default="BF-like time-Doppler spectrum")
    return parser.parse_args()


def main() -> int:
    args = arguments()
    rows = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid = [row for row in rows if row.get("valid") is True]
    if not valid:
        raise ValueError(f"No valid time-Doppler rows found in {args.input}")
    frequencies = np.asarray(valid[0]["frequencies_hz"], dtype=np.float64)
    if any(
        not np.array_equal(
            frequencies, np.asarray(row["frequencies_hz"], dtype=np.float64)
        )
        for row in valid[1:]
    ):
        raise ValueError("frequency axes are not identical")
    times = np.asarray(
        [row["end_counter"] * row["period_ms"] / 1000.0 for row in valid],
        dtype=np.float64,
    )
    spectrum = np.asarray(
        [row["combined_spectrum_relative_db"] for row in valid], dtype=np.float64
    )
    lower = float(np.percentile(spectrum, 10.0))
    upper = float(np.percentile(spectrum, 98.0))
    if upper <= lower:
        upper = lower + 1.0

    figure, axis = plt.subplots(figsize=(12, 5.5), constrained_layout=True)
    image = axis.pcolormesh(
        times,
        frequencies,
        spectrum.T,
        shading="nearest",
        cmap="magma",
        vmin=lower,
        vmax=upper,
    )
    for index, (start, end) in enumerate(args.motion_interval):
        axis.axvspan(
            start,
            end,
            color="#00a6d6",
            alpha=0.16,
            label="Known movement" if index == 0 else None,
        )
    axis.axhline(0.0, color="white", linewidth=0.7, alpha=0.65)
    axis.set(
        title=args.title,
        xlabel="Time since BF transmission start (s)",
        ylabel="Signed Doppler frequency (Hz)",
    )
    axis.set_ylim(float(frequencies[0]), float(frequencies[-1]))
    if args.motion_interval:
        axis.legend(loc="upper right")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Relative dynamic-channel power (dB)")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=170)
    plt.close(figure)
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "valid_rows": len(valid),
                "output": str(args.output),
                "time_range_s": [float(times[0]), float(times[-1])],
                "doppler_range_hz": [
                    float(frequencies[0]),
                    float(frequencies[-1]),
                ],
                "color_scale_db": [lower, upper],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
