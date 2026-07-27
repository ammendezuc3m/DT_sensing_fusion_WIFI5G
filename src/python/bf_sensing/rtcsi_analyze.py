#!/usr/bin/env python3
"""Offline RTCSI + CARM analysis and diagnostic spectrograms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .rtcsi_analysis import (
    RtCsiDopplerConfig,
    analyze_pairs,
    pair_directional_rows,
    read_jsonl,
    summarize,
    write_jsonl,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--forward", type=Path, required=True)
    parser.add_argument("--reverse", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-rounds", type=int)
    parser.add_argument("--round-period-ms", type=float, default=20.0)
    parser.add_argument("--window-rounds", type=int, default=128)
    parser.add_argument("--hop-rounds", type=int, default=10)
    parser.add_argument(
        "--minimum-received-fraction",
        type=float,
        default=0.65,
        help=(
            "minimum fraction of paired rounds per irregular-spectrum "
            "window; no missing samples are synthesized"
        ),
    )
    parser.add_argument("--min-doppler-hz", type=float, default=1.0)
    parser.add_argument("--max-doppler-hz", type=float)
    parser.add_argument("--center-frequency-hz", type=float, default=2.462e9)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--write-calibration", action="store_true")
    return parser.parse_args()


def robust_threshold(values: list[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {"median": None, "mad": None, "threshold": None}
    median = float(np.median(array))
    mad = float(np.median(np.abs(array - median)))
    # 1.4826 converts MAD to a Gaussian-equivalent standard deviation.
    return {
        "median": median,
        "mad": mad,
        "threshold": median + max(6.0 * 1.4826 * mad, 3.0),
    }


def classify(spectra: list[dict], calibration: dict | None) -> list[dict]:
    valid = [row for row in spectra if row.get("valid") is True]
    rtcsi_threshold = (
        calibration.get("rtcsi_peak_prominence", {}).get("threshold")
        if calibration
        else None
    )
    carm_threshold = (
        calibration.get("carm_peak_prominence", {}).get("threshold")
        if calibration
        else None
    )
    output = []
    for row in valid:
        rtcsi_score = float(row["peak_relative_db"])
        carm_score = float(row["carm_peak_relative_db"])
        motion = None
        if rtcsi_threshold is not None and carm_threshold is not None:
            motion = bool(
                rtcsi_score > float(rtcsi_threshold)
                or carm_score > float(carm_threshold)
            )
        output.append(
            {
                "schema": "alb_bf_rtcsi_motion_decision_v1",
                "start_round": row["start_round"],
                "end_round": row["end_round"],
                "center_time_s": (
                    0.5
                    * (row["start_round"] + row["end_round"])
                    * row["round_period_ms"]
                    / 1000.0
                ),
                "motion": motion,
                "rtcsi_peak_prominence_db": rtcsi_score,
                "carm_peak_prominence_db": carm_score,
                "peak_doppler_hz": row["peak_doppler_hz"],
                "path_length_speed_mps": row["peak_path_length_speed_mps"],
                "monostatic_equivalent_speed_mps": (
                    row["peak_monostatic_equivalent_speed_mps"]
                ),
            }
        )
    return output


def plot_spectrogram(spectra: list[dict], path: Path) -> bool:
    valid = [row for row in spectra if row.get("valid") is True]
    if not valid:
        return False
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    frequencies = np.asarray(valid[0]["frequencies_hz"])
    times = np.asarray(
        [
            0.5
            * (row["start_round"] + row["end_round"])
            * row["round_period_ms"]
            / 1000.0
            for row in valid
        ]
    )
    rtcsi = np.stack([row["spectrum_relative_db"] for row in valid]).T
    carm = np.stack(
        [row["carm_power_spectrum_relative_db"] for row in valid]
    ).T
    figure, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True, sharey=True)
    for axis, matrix, title in (
        (axes[0], rtcsi, "RTCSI complejo: H_AB · H_BA"),
        (axes[1], carm, "Potencia CSI + PCA (adaptación CARM)"),
    ):
        image = axis.pcolormesh(
            times,
            frequencies,
            matrix,
            shading="auto",
            cmap="magma",
            vmin=0.0,
            vmax=max(12.0, float(np.percentile(matrix, 98))),
        )
        axis.set_ylabel("Doppler (Hz)")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, label="Prominencia (dB)")
    axes[-1].set_xlabel("Tiempo (s)")
    figure.suptitle("BF-like round-trip CSI Doppler")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    return True


def main() -> int:
    args = arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    maximum = args.max_doppler_hz
    if maximum is None:
        maximum = 0.48 * (1000.0 / args.round_period_ms)
    config = RtCsiDopplerConfig(
        round_period_ms=args.round_period_ms,
        window_rounds=args.window_rounds,
        hop_rounds=args.hop_rounds,
        minimum_abs_doppler_hz=args.min_doppler_hz,
        maximum_abs_doppler_hz=maximum,
        minimum_received_fraction=args.minimum_received_fraction,
        center_frequency_hz=args.center_frequency_hz,
    )
    forward = read_jsonl(args.forward)
    reverse = read_jsonl(args.reverse)
    pairs = pair_directional_rows(forward, reverse)
    spectra = analyze_pairs(pairs, config)
    calibration = (
        json.loads(args.calibration.read_text(encoding="utf-8"))
        if args.calibration
        else None
    )
    decisions = classify(spectra, calibration)
    summary = summarize(
        forward, reverse, pairs, spectra, expected_rounds=args.expected_rounds
    )
    valid = [row for row in spectra if row.get("valid") is True]
    generated_calibration = {
        "schema": "alb_bf_rtcsi_empty_calibration_v1",
        "rtcsi_peak_prominence": robust_threshold(
            [float(row["peak_relative_db"]) for row in valid]
        ),
        "carm_peak_prominence": robust_threshold(
            [float(row["carm_peak_relative_db"]) for row in valid]
        ),
        "source_forward": str(args.forward),
        "source_reverse": str(args.reverse),
    }
    summary["calibration_applied"] = str(args.calibration) if args.calibration else None
    summary["motion_windows"] = sum(
        row["motion"] is True for row in decisions
    )
    summary["static_windows"] = sum(
        row["motion"] is False for row in decisions
    )
    summary["plot_written"] = plot_spectrogram(
        spectra, args.output_dir / "time-doppler.png"
    )
    write_jsonl(args.output_dir / "pairs.jsonl", pairs)
    write_jsonl(args.output_dir / "spectrogram.jsonl", spectra)
    write_jsonl(args.output_dir / "motion-decisions.jsonl", decisions)
    (args.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if args.write_calibration:
        (args.output_dir / "empty-calibration.json").write_text(
            json.dumps(generated_calibration, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if pairs else 3


if __name__ == "__main__":
    raise SystemExit(main())
