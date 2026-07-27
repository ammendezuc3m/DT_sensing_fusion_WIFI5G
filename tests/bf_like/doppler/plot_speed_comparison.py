#!/usr/bin/env python3
"""Compare stationary, slow, normal and fast BF-like captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.python.bf_sensing.doppler_motion import (
    DopplerConfig,
    iter_windows,
    load_calibration,
)
from plot_static_vs_motion import (
    _consecutive_phase_differences,
    _phase_limits,
    _phase_summary,
    _shared_color_scale,
    _spectrogram,
    _unique_packets,
)


LABELS = ("Parado", "Lento", "Normal", "Rápido")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stationary", type=Path, required=True)
    parser.add_argument("--slow", type=Path, required=True)
    parser.add_argument("--normal", type=Path, required=True)
    parser.add_argument("--fast", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--period-ms", type=float, default=10.0)
    parser.add_argument("--window-packets", type=int, default=128)
    parser.add_argument("--hop-packets", type=int, default=25)
    parser.add_argument("--maximum-doppler-hz", type=float, default=40.0)
    return parser.parse_args()


def _capture(
    path: Path,
    args: argparse.Namespace,
    calibration: dict,
) -> dict:
    features = path / "features.jsonl"
    packets = _unique_packets(features)
    spectrum = _spectrogram(
        packets,
        args.period_ms,
        args.window_packets,
        args.hop_packets,
        args.maximum_doppler_hz,
    )
    phase = _consecutive_phase_differences(packets)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    decision_config = DopplerConfig(
        period_ms=args.period_ms,
        window_packets=args.window_packets,
        hop_packets=args.hop_packets,
        minimum_doppler_hz=1.0,
        maximum_doppler_hz=args.maximum_doppler_hz,
        maximum_missing_fraction=0.20,
    )
    decisions = list(iter_windows(packets, decision_config, calibration))
    valid_decisions = [row for row in decisions if row.get("valid") is True]
    scored = [
        float(row["metric_margins_db"]["amplitude_shape_energy_db"])
        for row in valid_decisions
        if "metric_margins_db" in row
    ]
    motion = sum(
        float(row["metric_margins_db"]["amplitude_shape_energy_db"]) > 0.0
        for row in valid_decisions
        if "metric_margins_db" in row
    )
    return {
        "path": path,
        "packets": packets,
        "spectrum": spectrum,
        "phase": phase,
        "manifest": manifest,
        "decision_count": len(decisions),
        "valid_decision_count": len(valid_decisions),
        "motion_decision_count": motion,
        "motion_fraction": (
            motion / len(valid_decisions) if valid_decisions else None
        ),
        "median_score_db": float(np.median(scored)) if scored else None,
    }


def _plot_spectrograms(
    captures: list[dict],
    output: Path,
    maximum_doppler_hz: float,
) -> None:
    lower, upper = _shared_color_scale(
        [capture["spectrum"]["combined"] for capture in captures]
    )
    figure, axes = plt.subplots(
        4, 1, figsize=(13, 12), sharex=False, sharey=True, constrained_layout=True
    )
    image = None
    for axis, label, capture in zip(axes, LABELS, captures):
        spectrum = capture["spectrum"]
        image = axis.pcolormesh(
            spectrum["times"],
            spectrum["frequencies"],
            spectrum["combined"].T,
            shading="nearest",
            cmap="magma",
            vmin=lower,
            vmax=upper,
        )
        axis.axhline(0.0, color="white", linewidth=0.7, alpha=0.65)
        axis.set(
            title=label,
            xlabel="Tiempo desde el inicio (s)",
            ylabel="Doppler (Hz)",
        )
        axis.set_ylim(-maximum_doppler_hz, maximum_doppler_hz)
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes)
    colorbar.set_label("Potencia relativa del canal dinámico (dB)")
    figure.suptitle("BF-like: comparación Doppler por velocidad declarada")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_phase(captures: list[dict], output: Path) -> None:
    x_limits = _phase_limits(*(capture["phase"][0] for capture in captures))
    figure, axes = plt.subplots(
        4, 1, figsize=(13, 11), sharex=True, sharey=True, constrained_layout=True
    )
    for axis, label, capture in zip(axes, LABELS, captures):
        delta_t_ms, delta_phase_rad, _ = capture["phase"]
        axis.scatter(
            delta_t_ms,
            delta_phase_rad,
            s=0.7,
            alpha=0.07,
            color="black",
            linewidths=0,
            rasterized=True,
        )
        axis.axhline(0.0, color="#b2182b", linewidth=0.8, alpha=0.7)
        axis.set(title=label, ylabel="Δfase (rad)")
        axis.set_ylim(-np.pi, np.pi)
        axis.set_xlim(*x_limits)
    axes[-1].set_xlabel("Δt entre tramas recibidas (ms)")
    figure.suptitle(
        "Diferencia de fase saneada entre tramas BF-like consecutivas"
    )
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _plot_metrics(captures: list[dict], output: Path) -> None:
    reception = [
        float(capture["manifest"]["reception_percent"]) for capture in captures
    ]
    median_score = [
        (
            capture["median_score_db"]
            if capture["median_score_db"] is not None
            else np.nan
        )
        for capture in captures
    ]
    valid_fraction = [
        (
            100.0
            * capture["valid_decision_count"]
            / capture["decision_count"]
            if capture["decision_count"]
            else np.nan
        )
        for capture in captures
    ]
    motion_fraction = [
        (
            100.0 * capture["motion_fraction"]
            if capture["motion_fraction"] is not None
            else np.nan
        )
        for capture in captures
    ]
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    panels = (
        (axes[0, 0], reception, "Tramas recuperadas", "%"),
        (axes[0, 1], valid_fraction, "Ventanas Doppler válidas", "%"),
        (axes[1, 0], motion_fraction, "MOTION entre ventanas válidas", "%"),
        (axes[1, 1], median_score, "Score Doppler mediano", "dB"),
    )
    positions = np.arange(len(LABELS))
    for axis, values, title, unit in panels:
        axis.bar(positions, values, color="#4477aa")
        axis.set_xticks(positions, LABELS)
        axis.set(title=title, ylabel=unit)
        axis.grid(axis="y", alpha=0.2)
        for position, value in zip(positions, values):
            if np.isfinite(value):
                axis.text(
                    position,
                    value,
                    f"{value:.2f}" if unit == "dB" else f"{value:.1f}",
                    ha="center",
                    va="bottom",
                )
    figure.suptitle("Calidad y respuesta de las capturas BF-like")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> int:
    args = arguments()
    paths = (args.stationary, args.slow, args.normal, args.fast)
    calibration = load_calibration(args.stationary / "empty-calibration.json")
    captures = [_capture(path, args, calibration) for path in paths]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    doppler = args.output_dir / "speed-comparison-doppler.png"
    phase = args.output_dir / "speed-comparison-phase-difference.png"
    metrics = args.output_dir / "speed-comparison-metrics.png"
    summary_path = args.output_dir / "speed-comparison-summary.json"
    _plot_spectrograms(captures, doppler, args.maximum_doppler_hz)
    _plot_phase(captures, phase)
    _plot_metrics(captures, metrics)

    rows = []
    for label, capture in zip(LABELS, captures):
        phase_values = _phase_summary(capture["phase"])
        rows.append(
            {
                "label": label,
                "capture": str(capture["path"]),
                "received_frames": len(capture["packets"]),
                "reception_percent": float(
                    capture["manifest"]["reception_percent"]
                ),
                "spectrogram_windows": len(capture["spectrum"]["rows"]),
                "decision_windows": capture["decision_count"],
                "valid_decision_windows": capture["valid_decision_count"],
                "motion_decision_windows": capture["motion_decision_count"],
                "motion_fraction_of_valid": capture["motion_fraction"],
                "median_decision_score_db": capture["median_score_db"],
                **phase_values,
            }
        )
    summary = {
        "captures": rows,
        "period_ms": args.period_ms,
        "window_packets": args.window_packets,
        "hop_packets": args.hop_packets,
        "doppler_range_hz": [
            -args.maximum_doppler_hz,
            args.maximum_doppler_hz,
        ],
        "plots": {
            "doppler": str(doppler),
            "phase_difference": str(phase),
            "metrics": str(metrics),
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        raise SystemExit(f"ERROR: {error}") from error
