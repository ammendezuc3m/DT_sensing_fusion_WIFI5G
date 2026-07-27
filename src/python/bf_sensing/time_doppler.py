#!/usr/bin/env python3
"""Time-Doppler spectrum from repeated single-antenna BF-like CSI frames.

The OFDM FFT produces CSI over subcarriers.  This module performs a second,
slow-time Fourier transform over repeated frames.  It deliberately uses the
packet counter as the time axis and a direct non-uniform DFT, so missing frames
do not need to be invented through interpolation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from .doppler_motion import CsiPacket


SCHEMA = "alb_bf_time_doppler_v1"
_EPS = np.finfo(np.float64).tiny


@dataclass(frozen=True)
class TimeDopplerConfig:
    period_ms: float = 10.0
    window_packets: int = 128
    minimum_abs_doppler_hz: float = 2.0
    maximum_abs_doppler_hz: float = 40.0
    minimum_received_fraction: float = 0.55
    selected_subcarriers: int = 20
    pca_components: int = 3

    @property
    def slow_time_rate_hz(self) -> float:
        return 1000.0 / self.period_ms

    def validate(self) -> None:
        if self.period_ms <= 0:
            raise ValueError("period_ms must be positive")
        if self.window_packets < 16:
            raise ValueError("window_packets must be at least 16")
        nyquist = self.slow_time_rate_hz / 2.0
        if not (
            0.0
            < self.minimum_abs_doppler_hz
            < self.maximum_abs_doppler_hz
            < nyquist
        ):
            raise ValueError(
                "Doppler limits must satisfy 0 < minimum < maximum < Nyquist"
            )
        if not 0.0 < self.minimum_received_fraction <= 1.0:
            raise ValueError("minimum_received_fraction must be in (0,1]")
        if not 2 <= self.selected_subcarriers <= 52:
            raise ValueError("selected_subcarriers must be in [2,52]")
        if self.pca_components < 1:
            raise ValueError("pca_components must be positive")


def _frequency_axis(config: TimeDopplerConfig) -> np.ndarray:
    frequencies = np.fft.fftfreq(
        config.window_packets, d=config.period_ms / 1000.0
    )
    selected = (
        (np.abs(frequencies) >= config.minimum_abs_doppler_hz)
        & (np.abs(frequencies) <= config.maximum_abs_doppler_hz)
    )
    return np.sort(frequencies[selected])


def _correlation_selected(amplitude_shape: np.ndarray, count: int) -> np.ndarray:
    """Select subcarriers with the most mutually consistent power dynamics."""
    if count >= amplitude_shape.shape[1]:
        return np.arange(amplitude_shape.shape[1], dtype=np.int64)
    centered = amplitude_shape - np.mean(amplitude_shape, axis=0, keepdims=True)
    scale = np.sqrt(np.sum(centered * centered, axis=0))
    usable = scale > 1.0e-9
    normalized = np.zeros_like(centered)
    normalized[:, usable] = centered[:, usable] / scale[usable]
    correlation = np.abs(normalized.T @ normalized)
    np.fill_diagonal(correlation, 0.0)
    score = np.sum(correlation, axis=1) / max(amplitude_shape.shape[1] - 1, 1)
    return np.sort(np.argsort(score)[-count:])


def _principal_scores(values: np.ndarray, components: int) -> np.ndarray:
    centered = values - np.mean(values, axis=0, keepdims=True)
    if not np.any(np.abs(centered) > 0):
        return np.zeros((values.shape[0], 1), dtype=np.complex128)
    u, singular, _ = np.linalg.svd(centered, full_matrices=False)
    keep = min(components, singular.size)
    return u[:, :keep] * singular[None, :keep]


def _subcarrier_differential_phase(csi: np.ndarray) -> np.ndarray:
    """Cancel packet-common phase and the mean linear phase slope.

    This is not the two-RX-antenna conjugate multiplication used by Widar3.0.
    With one RX channel, adjacent subcarriers are multiplied conjugately to
    remove common phase.  The circular mean across pairs then removes the
    packet-common adjacent-subcarrier slope caused mainly by timing offset.
    """
    adjacent = csi[:, 1:] * np.conjugate(csi[:, :-1])
    adjacent /= np.maximum(np.abs(adjacent), 1.0e-12)
    mean_slope = np.angle(np.sum(adjacent, axis=1, keepdims=True))
    sanitized = adjacent * np.exp(-1j * mean_slope)
    return sanitized


def _nonuniform_spectrum(
    scores: np.ndarray,
    relative_counters: np.ndarray,
    frequencies_hz: np.ndarray,
    config: TimeDopplerConfig,
) -> np.ndarray:
    """Direct slow-time DFT evaluated only at actually received counters."""
    weights_full = np.hanning(config.window_packets).astype(np.float64)
    weights = weights_full[relative_counters]
    times_s = relative_counters.astype(np.float64) * config.period_ms / 1000.0
    # A changing AGC level, temperature drift or residual synchronization error
    # can create a large first-bin lobe without representing a moving reflector.
    # Remove one affine trend from every PCA component on the actual timestamps.
    centered_time = times_s - np.mean(times_s)
    design = np.column_stack((np.ones_like(centered_time), centered_time))
    coefficients, _, _, _ = np.linalg.lstsq(design, scores, rcond=None)
    scores = scores - design @ coefficients
    kernel = np.exp(-2j * np.pi * frequencies_hz[:, None] * times_s[None, :])
    transformed = kernel @ (scores * weights[:, None])
    normalization = max(float(np.sum(weights * weights)), _EPS)
    return np.mean(np.abs(transformed) ** 2, axis=1) / normalization


def _relative_spectrum(
    amplitude_power: np.ndarray, phase_power: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    amp_relative = amplitude_power / max(float(np.median(amplitude_power)), _EPS)
    phase_relative = phase_power / max(float(np.median(phase_power)), _EPS)
    combined = 0.5 * amp_relative + 0.5 * phase_relative
    to_db = lambda value: 10.0 * np.log10(np.maximum(value, _EPS))
    return to_db(amp_relative), to_db(phase_relative), to_db(combined)


def analyze_time_doppler(
    packets: Sequence[CsiPacket],
    end_counter: int,
    config: TimeDopplerConfig,
) -> dict:
    config.validate()
    start_counter = end_counter - config.window_packets + 1
    by_counter = {
        packet.packet_counter: packet
        for packet in packets
        if start_counter <= packet.packet_counter <= end_counter
    }
    received = len(by_counter)
    missing = config.window_packets - received
    missing_fraction = missing / config.window_packets
    output = {
        "schema": SCHEMA,
        "start_counter": start_counter,
        "end_counter": end_counter,
        "expected_packets": config.window_packets,
        "received_packets": received,
        "missing_packets": missing,
        "missing_fraction": missing_fraction,
        "period_ms": config.period_ms,
        "slow_time_rate_hz": config.slow_time_rate_hz,
        "window_duration_s": config.window_packets / config.slow_time_rate_hz,
        "method": {
            "time_transform": "direct_nonuniform_dft_on_packet_counter",
            "amplitude": "correlation_selection_plus_pca",
            "phase": "adjacent_subcarrier_conjugate_plus_slope_removal_plus_pca",
        },
        "config": asdict(config),
    }
    minimum_received = max(
        16, int(math.ceil(config.minimum_received_fraction * config.window_packets))
    )
    if received < minimum_received:
        output.update(
            {
                "valid": False,
                "invalid_reason": "insufficient_received_packets",
                "quality": "INVALID",
            }
        )
        return output

    counters = np.asarray(sorted(by_counter), dtype=np.int64)
    relative = counters - start_counter
    csi = np.stack([by_counter[int(counter)].csi for counter in counters]).astype(
        np.complex128
    )
    gaps = np.diff(np.concatenate(([start_counter - 1], counters, [end_counter + 1])))
    max_gap_packets = max(int(np.max(gaps) - 1), 0)
    if missing_fraction <= 0.15 and max_gap_packets <= 4:
        quality = "HIGH"
    elif missing_fraction <= 0.30 and max_gap_packets <= 12:
        quality = "MEDIUM"
    else:
        quality = "LOW"

    amplitude_db = 20.0 * np.log10(np.maximum(np.abs(csi), 1.0e-12))
    amplitude_shape = amplitude_db - np.median(amplitude_db, axis=1, keepdims=True)
    selected = _correlation_selected(
        amplitude_shape, min(config.selected_subcarriers, amplitude_shape.shape[1])
    )
    amplitude_scores = _principal_scores(
        amplitude_shape[:, selected], config.pca_components
    )
    phase_scores = _principal_scores(
        _subcarrier_differential_phase(csi), config.pca_components
    )
    frequencies = _frequency_axis(config)
    amplitude_power = _nonuniform_spectrum(
        amplitude_scores, relative, frequencies, config
    )
    phase_power = _nonuniform_spectrum(phase_scores, relative, frequencies, config)
    amplitude_db_relative, phase_db_relative, combined_db = _relative_spectrum(
        amplitude_power, phase_power
    )
    peak_index = int(np.argmax(combined_db))
    positive_energy = float(np.sum(np.exp(combined_db[frequencies > 0] / 10.0)))
    negative_energy = float(np.sum(np.exp(combined_db[frequencies < 0] / 10.0)))
    signed_balance = 10.0 * math.log10(
        max(positive_energy, _EPS) / max(negative_energy, _EPS)
    )
    output.update(
        {
            "valid": True,
            "quality": quality,
            "max_gap_packets": max_gap_packets,
            "selected_subcarrier_indices": [int(value) for value in selected],
            "frequencies_hz": [float(value) for value in frequencies],
            "amplitude_spectrum_relative_db": [
                float(value) for value in amplitude_db_relative
            ],
            "phase_spectrum_relative_db": [
                float(value) for value in phase_db_relative
            ],
            "combined_spectrum_relative_db": [
                float(value) for value in combined_db
            ],
            "peak_doppler_hz": float(frequencies[peak_index]),
            "peak_relative_db": float(combined_db[peak_index]),
            "signed_energy_balance_db": signed_balance,
            "snr_mean_db": float(
                np.nanmean([by_counter[int(counter)].snr_db for counter in counters])
            ),
            "cfo_mean_hz": float(
                np.nanmean([by_counter[int(counter)].cfo_hz for counter in counters])
            ),
        }
    )
    return output


def spectrum_sparkline(row: dict, columns: int = 41) -> str:
    """Compact signed-Doppler heat row for an SSH terminal."""
    if row.get("valid") is not True:
        return ""
    values = np.asarray(row["combined_spectrum_relative_db"], dtype=np.float64)
    groups = np.array_split(values, min(columns, values.size))
    reduced = np.asarray([float(np.max(group)) for group in groups])
    floor_db = 0.0
    ceiling_db = max(8.0, float(np.percentile(reduced, 95.0)))
    levels = " ▁▂▃▄▅▆▇█"
    scaled = np.clip((reduced - floor_db) / (ceiling_db - floor_db), 0.0, 1.0)
    indices = np.rint(scaled * (len(levels) - 1)).astype(int)
    return "".join(levels[index] for index in indices)


def compact_spectrum_line(row: dict) -> str:
    time_s = float(row["end_counter"]) * float(row["period_ms"]) / 1000.0
    if row.get("valid") is not True:
        return (
            f"SPECTRUM | t={time_s:6.2f}s | INVALID | "
            f"rx={row['received_packets']:3d}/{row['expected_packets']}"
        )
    return (
        f"SPECTRUM | t={time_s:6.2f}s | -40 Hz "
        f"{spectrum_sparkline(row)} +40 Hz | "
        f"peak={row['peak_doppler_hz']:+6.2f} Hz | "
        f"rel={row['peak_relative_db']:+5.1f} dB | "
        f"quality={row['quality']}"
    )
