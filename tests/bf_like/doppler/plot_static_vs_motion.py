#!/usr/bin/env python3
"""Compare stationary and moving BF-like captures in Doppler and phase."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.python.bf_sensing.doppler_motion import CsiPacket, iter_jsonl_packets
from src.python.bf_sensing.time_doppler import (
    TimeDopplerConfig,
    analyze_time_doppler,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stationary", type=Path, required=True)
    parser.add_argument("--moving", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--period-ms", type=float, default=10.0)
    parser.add_argument("--window-packets", type=int, default=128)
    parser.add_argument("--hop-packets", type=int, default=25)
    parser.add_argument("--maximum-doppler-hz", type=float, default=40.0)
    return parser.parse_args()


def _unique_packets(path: Path) -> list[CsiPacket]:
    by_counter = {packet.packet_counter: packet for packet in iter_jsonl_packets(path)}
    packets = [by_counter[counter] for counter in sorted(by_counter)]
    if len(packets) < 16:
        raise ValueError(f"{path} contains only {len(packets)} usable BF-like frames")
    return packets


def _spectrogram(
    packets: list[CsiPacket],
    period_ms: float,
    window_packets: int,
    hop_packets: int,
    maximum_doppler_hz: float,
) -> dict:
    config = TimeDopplerConfig(
        period_ms=period_ms,
        window_packets=window_packets,
        minimum_abs_doppler_hz=0.5,
        maximum_abs_doppler_hz=maximum_doppler_hz,
    )
    first = packets[0].packet_counter
    last = packets[-1].packet_counter
    rows = []
    first_end = first + window_packets - 1
    for end_counter in range(first_end, last + 1, hop_packets):
        row = analyze_time_doppler(packets, end_counter, config)
        if row.get("valid") is True:
            rows.append(row)
    if not rows:
        raise ValueError("capture contains no valid time-Doppler windows")
    frequencies = np.asarray(rows[0]["frequencies_hz"], dtype=np.float64)
    times = np.asarray(
        [
            (row["end_counter"] - first) * period_ms / 1000.0
            for row in rows
        ],
        dtype=np.float64,
    )
    combined = np.asarray(
        [row["combined_spectrum_relative_db"] for row in rows],
        dtype=np.float64,
    )
    phase = np.asarray(
        [row["phase_spectrum_relative_db"] for row in rows],
        dtype=np.float64,
    )
    return {
        "rows": rows,
        "frequencies": frequencies,
        "times": times,
        "combined": combined,
        "phase": phase,
    }


def _sanitized_adjacent_phase(csi: np.ndarray) -> np.ndarray:
    """Remove packet-common phase and the mean subcarrier phase slope."""
    adjacent = csi[1:] * np.conjugate(csi[:-1])
    adjacent /= np.maximum(np.abs(adjacent), 1.0e-12)
    mean_slope = np.angle(np.sum(adjacent))
    return adjacent * np.exp(-1j * mean_slope)


def _consecutive_phase_differences(
    packets: list[CsiPacket],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    delta_t_ms: list[float] = []
    delta_phase_rad: list[float] = []
    counter_gap: list[int] = []
    for previous, current in zip(packets, packets[1:]):
        gap = current.packet_counter - previous.packet_counter
        if gap <= 0:
            continue
        sample_delta = current.sample_offset - previous.sample_offset
        if sample_delta > 0:
            elapsed_ms = sample_delta / previous.sample_rate_hz * 1000.0
        else:
            elapsed_ms = gap * 10.0
        previous_phase = _sanitized_adjacent_phase(previous.csi)
        current_phase = _sanitized_adjacent_phase(current.csi)
        difference = np.angle(current_phase * np.conjugate(previous_phase))
        delta_t_ms.extend([elapsed_ms] * difference.size)
        delta_phase_rad.extend(float(value) for value in difference)
        counter_gap.extend([gap] * difference.size)
    return (
        np.asarray(delta_t_ms, dtype=np.float64),
        np.asarray(delta_phase_rad, dtype=np.float64),
        np.asarray(counter_gap, dtype=np.int64),
    )


def _shared_color_scale(values: list[np.ndarray]) -> tuple[float, float]:
    merged = np.concatenate([value.ravel() for value in values])
    lower = float(np.percentile(merged, 5.0))
    upper = float(np.percentile(merged, 99.0))
    if upper <= lower:
        upper = lower + 1.0
    return lower, upper


def _plot_spectrograms(
    stationary: dict,
    moving: dict,
    output: Path,
    maximum_doppler_hz: float,
) -> None:
    lower, upper = _shared_color_scale(
        [stationary["combined"], moving["combined"]]
    )
    figure, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=False, sharey=True, constrained_layout=True
    )
    image = None
    for axis, data, title in (
        (axes[0], stationary, "Persona parada"),
        (axes[1], moving, "Persona en movimiento"),
    ):
        image = axis.pcolormesh(
            data["times"],
            data["frequencies"],
            data["combined"].T,
            shading="nearest",
            cmap="magma",
            vmin=lower,
            vmax=upper,
        )
        axis.axhline(0.0, color="white", linewidth=0.7, alpha=0.65)
        axis.set(
            title=title,
            xlabel="Tiempo desde el inicio de la transmisión (s)",
            ylabel="Frecuencia Doppler (Hz)",
        )
        axis.set_ylim(-maximum_doppler_hz, maximum_doppler_hz)
    assert image is not None
    colorbar = figure.colorbar(image, ax=axes)
    colorbar.set_label("Potencia relativa del canal dinámico (dB)")
    figure.suptitle("BF-like: espectrograma Doppler comparativo")
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _phase_limits(*delta_t_values: np.ndarray) -> tuple[float, float]:
    merged = np.concatenate(delta_t_values)
    lower = max(0.0, float(np.percentile(merged, 0.1)) - 0.5)
    upper = float(np.percentile(merged, 99.5)) + 1.0
    return lower, max(upper, lower + 1.0)


def _plot_phase_differences(
    stationary_phase: tuple[np.ndarray, np.ndarray, np.ndarray],
    moving_phase: tuple[np.ndarray, np.ndarray, np.ndarray],
    output: Path,
) -> None:
    x_limits = _phase_limits(stationary_phase[0], moving_phase[0])
    figure, axes = plt.subplots(
        2, 1, figsize=(12, 8), sharex=True, sharey=True, constrained_layout=True
    )
    for axis, values, title in (
        (axes[0], stationary_phase, "Persona parada"),
        (axes[1], moving_phase, "Persona en movimiento"),
    ):
        delta_t_ms, delta_phase_rad, _ = values
        axis.scatter(
            delta_t_ms,
            delta_phase_rad,
            s=0.8,
            alpha=0.08,
            color="black",
            linewidths=0,
            rasterized=True,
        )
        axis.axhline(0.0, color="#b2182b", linewidth=0.8, alpha=0.7)
        axis.set(
            title=title,
            ylabel="Diferencia de fase saneada (rad)",
        )
        axis.set_ylim(-math.pi, math.pi)
        axis.set_xlim(*x_limits)
    axes[-1].set_xlabel("Δt entre tramas BF-like recibidas (ms)")
    figure.suptitle(
        "Diferencia de fase entre tramas consecutivas "
        "(fase común y pendiente eliminadas)"
    )
    figure.savefig(output, dpi=180)
    plt.close(figure)


def _phase_summary(
    values: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict:
    delta_t_ms, delta_phase_rad, counter_gap = values
    circular_resultant = abs(np.mean(np.exp(1j * delta_phase_rad)))
    circular_std = math.sqrt(
        max(0.0, -2.0 * math.log(max(circular_resultant, np.finfo(float).tiny)))
    )
    return {
        "phase_samples": int(delta_phase_rad.size),
        "median_abs_phase_difference_rad": float(
            np.median(np.abs(delta_phase_rad))
        ),
        "circular_std_rad": float(circular_std),
        "median_delta_t_ms": float(np.median(delta_t_ms)),
        "p95_delta_t_ms": float(np.percentile(delta_t_ms, 95.0)),
        "received_pair_gap_counts": {
            str(int(gap)): int(np.sum(counter_gap == gap) // 51)
            for gap in np.unique(counter_gap)
        },
    }


def main() -> int:
    args = arguments()
    stationary_packets = _unique_packets(args.stationary)
    moving_packets = _unique_packets(args.moving)
    stationary_spectrum = _spectrogram(
        stationary_packets,
        args.period_ms,
        args.window_packets,
        args.hop_packets,
        args.maximum_doppler_hz,
    )
    moving_spectrum = _spectrogram(
        moving_packets,
        args.period_ms,
        args.window_packets,
        args.hop_packets,
        args.maximum_doppler_hz,
    )
    stationary_phase = _consecutive_phase_differences(stationary_packets)
    moving_phase = _consecutive_phase_differences(moving_packets)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    doppler_output = args.output_dir / "static-vs-motion-doppler.png"
    phase_output = args.output_dir / "static-vs-motion-phase-difference.png"
    summary_output = args.output_dir / "static-vs-motion-summary.json"
    _plot_spectrograms(
        stationary_spectrum,
        moving_spectrum,
        doppler_output,
        args.maximum_doppler_hz,
    )
    _plot_phase_differences(stationary_phase, moving_phase, phase_output)

    summary = {
        "stationary": {
            "received_frames": len(stationary_packets),
            "valid_spectrogram_windows": len(stationary_spectrum["rows"]),
            **_phase_summary(stationary_phase),
        },
        "moving": {
            "received_frames": len(moving_packets),
            "valid_spectrogram_windows": len(moving_spectrum["rows"]),
            **_phase_summary(moving_phase),
        },
        "period_ms": args.period_ms,
        "window_packets": args.window_packets,
        "hop_packets": args.hop_packets,
        "doppler_range_hz": [
            -args.maximum_doppler_hz,
            args.maximum_doppler_hz,
        ],
        "doppler_plot": str(doppler_output),
        "phase_difference_plot": str(phase_output),
    }
    summary_output.write_text(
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
