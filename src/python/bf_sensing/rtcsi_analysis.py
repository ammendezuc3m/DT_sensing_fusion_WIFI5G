#!/usr/bin/env python3
"""Pair directional CSI estimates and reproduce the RTCSI Doppler pipeline."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np


PAIR_SCHEMA = "alb_bf_rtcsi_pair_v1"
SPECTRUM_SCHEMA = "alb_bf_rtcsi_doppler_v1"


@dataclass(frozen=True)
class RtCsiDopplerConfig:
    round_period_ms: float = 20.0
    window_rounds: int = 128
    hop_rounds: int = 10
    minimum_abs_doppler_hz: float = 2.0
    maximum_abs_doppler_hz: float = 24.0
    minimum_received_fraction: float = 0.65
    center_frequency_hz: float = 2.462e9

    @property
    def round_rate_hz(self) -> float:
        return 1000.0 / self.round_period_ms

    def validate(self) -> None:
        if self.round_period_ms <= 0:
            raise ValueError("round_period_ms must be positive")
        if self.window_rounds < 32:
            raise ValueError("window_rounds must be at least 32")
        if self.hop_rounds < 1:
            raise ValueError("hop_rounds must be positive")
        if not 0.0 < self.minimum_received_fraction <= 1.0:
            raise ValueError(
                "minimum_received_fraction must lie in (0, 1]"
            )
        nyquist = self.round_rate_hz / 2.0
        if not 0 < self.minimum_abs_doppler_hz < self.maximum_abs_doppler_hz < nyquist:
            raise ValueError("Doppler band must lie strictly below Nyquist")


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, sort_keys=True) + "\n")


def pair_directional_rows(forward: list[dict], reverse: list[dict]) -> list[dict]:
    by_forward = {int(row["round_index"]): row for row in forward}
    by_reverse = {int(row["round_index"]): row for row in reverse}
    paired = []
    for round_index in sorted(by_forward.keys() & by_reverse.keys()):
        ab = by_forward[round_index]
        ba = by_reverse[round_index]
        # When the auxiliary response code is reliable it provides a second
        # identity check.  A noisy code must not discard an otherwise valid
        # preamble/timing capture: it is metadata, not the CSI measurement.
        if (
            ba.get("round_code_verified") is True
            and
            "capture_round_index" in ab
            and "decoded_round_code" in ba
            and int(ab["capture_round_index"])
            != int(ba["decoded_round_code"])
        ):
            continue
        h_ab = complex(float(ab["h0_real"]), float(ab["h0_imag"]))
        h_ba = complex(float(ba["h0_real"]), float(ba["h0_imag"]))
        h_rt = h_ab * h_ba
        if "bf_ltf_csi_interleaved" in ab:
            ab_flat = np.asarray(ab["bf_ltf_csi_interleaved"], dtype=np.float64)
            ab_csi = (
                (ab_flat[0::2] + 1j * ab_flat[1::2])
                .reshape(8, 52)
                .mean(axis=0)
            )
        else:
            ab_csi = np.full(52, h_ab, dtype=np.complex128)
        if "bf_ltf_csi_interleaved" in ba:
            ba_flat = np.asarray(ba["bf_ltf_csi_interleaved"], dtype=np.float64)
            ba_csi = (
                (ba_flat[0::2] + 1j * ba_flat[1::2])
                .reshape(8, 52)
                .mean(axis=0)
            )
        else:
            ba_csi = np.full(52, h_ba, dtype=np.complex128)
        rt_csi = ab_csi * ba_csi
        paired.append(
            {
                "schema": PAIR_SCHEMA,
                "round_index": round_index,
                "h_ab_real": h_ab.real,
                "h_ab_imag": h_ab.imag,
                "h_ba_real": h_ba.real,
                "h_ba_imag": h_ba.imag,
                "h_rt_real": h_rt.real,
                "h_rt_imag": h_rt.imag,
                "h_rt_amplitude": abs(h_rt),
                "h_rt_phase_rad": float(np.angle(h_rt)),
                "h_rt_subcarriers_shape": [52],
                "h_rt_subcarriers_interleaved": [
                    component
                    for value in rt_csi
                    for component in (float(value.real), float(value.imag))
                ],
                "forward_cfo_hz": float(ab["cfo_hz"]),
                "reverse_cfo_hz": float(ba["cfo_hz"]),
                "forward_snr_proxy_db": float(ab["snr_proxy_db"]),
                "reverse_snr_proxy_db": float(ba["snr_proxy_db"]),
                "forward_observed_unix_ns": int(ab["observed_unix_ns"]),
                "reverse_observed_unix_ns": int(ba["observed_unix_ns"]),
                "forward_round_code_verified": bool(
                    ab.get("round_code_verified", False)
                ),
                "reverse_round_code_verified": bool(
                    ba.get("round_code_verified", False)
                ),
                "response_sequence_match": (
                    int(ab["capture_round_index"])
                    == int(ba["decoded_round_code"])
                    if (
                        "capture_round_index" in ab
                        and "decoded_round_code" in ba
                    )
                    else None
                ),
            }
        )
    return paired


def _frequency_axis(config: RtCsiDopplerConfig) -> np.ndarray:
    frequencies = np.fft.fftfreq(
        config.window_rounds, d=config.round_period_ms / 1000.0
    )
    selected = (
        (np.abs(frequencies) >= config.minimum_abs_doppler_hz)
        & (np.abs(frequencies) <= config.maximum_abs_doppler_hz)
    )
    return np.sort(frequencies[selected])


def _direct_spectrum(
    values: np.ndarray,
    relative_rounds: np.ndarray,
    frequencies: np.ndarray,
    config: RtCsiDopplerConfig,
) -> np.ndarray:
    times = relative_rounds * config.round_period_ms / 1000.0
    weights = np.hanning(config.window_rounds)[relative_rounds]
    centered_time = times - float(np.mean(times))
    design = np.column_stack((np.ones(times.size), centered_time))
    coefficients, _, _, _ = np.linalg.lstsq(design, values, rcond=None)
    dynamic = values - design @ coefficients
    kernel = np.exp(-2j * np.pi * frequencies[:, None] * times[None, :])
    transformed = kernel @ (dynamic * weights)
    return np.abs(transformed) ** 2 / max(float(np.sum(weights**2)), 1.0e-15)


def _rt_subcarriers(row: dict) -> np.ndarray:
    flat = np.asarray(row["h_rt_subcarriers_interleaved"], dtype=np.float64)
    return flat[0::2] + 1j * flat[1::2]


def _carm_power_spectrum(
    rows: list[dict],
    relative_rounds: np.ndarray,
    frequencies: np.ndarray,
    config: RtCsiDopplerConfig,
) -> tuple[np.ndarray, list[float]]:
    """CARM-style fusion: static removal, PCA and spectral energy.

    CARM discarded PC1 because Intel 5300 internal-state noise dominated it.
    Our SDR does not have that NIC artefact, so we retain PC1 and expose its
    explained variance.  This avoids throwing away the strongest movement
    component while preserving the paper's correlated-subcarrier fusion.
    """
    # Under reciprocity |H_AB * H_BA| ~= |H|^2, which is already the CFR
    # power used by CARM. Squaring again would incorrectly produce |H|^4.
    power = np.stack([np.abs(_rt_subcarriers(row)) for row in rows])
    centered = power - np.mean(power, axis=0, keepdims=True)
    scale = np.std(centered, axis=0, keepdims=True)
    normalized = centered / np.maximum(scale, 1.0e-12)
    u, singular, _ = np.linalg.svd(normalized, full_matrices=False)
    count = min(5, singular.size)
    components = u[:, :count] * singular[:count]
    component_power = np.stack(
        [
            _direct_spectrum(
                components[:, index],
                relative_rounds,
                frequencies,
                config,
            )
            for index in range(count)
        ]
    )
    total = np.sum(component_power, axis=0)
    variance = singular**2
    explained = variance / max(float(np.sum(variance)), 1.0e-15)
    return total, [float(value) for value in explained[:count]]


def analyze_pairs(
    pairs: list[dict], config: RtCsiDopplerConfig
) -> list[dict]:
    config.validate()
    by_round = {
        int(row["round_index"]): complex(
            float(row["h_rt_real"]), float(row["h_rt_imag"])
        )
        for row in pairs
    }
    rows_by_round = {int(row["round_index"]): row for row in pairs}
    if not by_round:
        return []
    first = min(by_round)
    last = max(by_round)
    frequencies = _frequency_axis(config)
    output = []
    end = first + config.window_rounds - 1
    minimum = int(math.ceil(config.minimum_received_fraction * config.window_rounds))
    while end <= last:
        start = end - config.window_rounds + 1
        counters = np.asarray(
            [counter for counter in sorted(by_round) if start <= counter <= end],
            dtype=np.int64,
        )
        row = {
            "schema": SPECTRUM_SCHEMA,
            "start_round": start,
            "end_round": end,
            "expected_rounds": config.window_rounds,
            "received_rounds": int(counters.size),
            "missing_rounds": int(config.window_rounds - counters.size),
            "round_period_ms": config.round_period_ms,
            "config": asdict(config),
        }
        if counters.size < minimum:
            row.update({"valid": False, "invalid_reason": "insufficient_pairs"})
            output.append(row)
            end += config.hop_rounds
            continue
        relative = counters - start
        selected_rows = [rows_by_round[int(counter)] for counter in counters]
        values = np.asarray([by_round[int(counter)] for counter in counters])
        rtcsi_power = _direct_spectrum(values, relative, frequencies, config)
        rtcsi_reference = max(
            float(np.median(rtcsi_power)), np.finfo(np.float64).tiny
        )
        rtcsi_relative_db = 10.0 * np.log10(
            np.maximum(rtcsi_power / rtcsi_reference, 1.0e-15)
        )
        rtcsi_peak = int(np.argmax(rtcsi_power))
        carm_power, explained = _carm_power_spectrum(
            selected_rows, relative, frequencies, config
        )
        carm_reference = max(
            float(np.median(carm_power)), np.finfo(np.float64).tiny
        )
        carm_relative_db = 10.0 * np.log10(
            np.maximum(carm_power / carm_reference, 1.0e-15)
        )
        carm_peak = int(np.argmax(carm_power))
        band_energy_db = 10.0 * math.log10(
            max(float(np.mean(rtcsi_power)), np.finfo(np.float64).tiny)
        )
        wavelength_m = 299_792_458.0 / config.center_frequency_hz
        row.update(
            {
                "valid": True,
                "frequencies_hz": [float(value) for value in frequencies],
                "spectrum_relative_db": [
                    float(value) for value in rtcsi_relative_db
                ],
                "peak_doppler_hz": float(frequencies[rtcsi_peak]),
                "peak_relative_db": float(rtcsi_relative_db[rtcsi_peak]),
                "dynamic_band_energy_db": band_energy_db,
                "carm_power_spectrum_relative_db": [
                    float(value) for value in carm_relative_db
                ],
                "carm_peak_abs_doppler_hz": float(
                    abs(frequencies[carm_peak])
                ),
                "carm_peak_relative_db": float(carm_relative_db[carm_peak]),
                "carm_pca_explained_variance": explained,
                "peak_path_length_speed_mps": float(
                    abs(frequencies[rtcsi_peak]) * wavelength_m
                ),
                "peak_monostatic_equivalent_speed_mps": float(
                    abs(frequencies[rtcsi_peak]) * wavelength_m / 2.0
                ),
            }
        )
        output.append(row)
        end += config.hop_rounds
    return output


def phase_stability(rows: list[dict], prefix: str) -> dict:
    if len(rows) < 2:
        return {f"{prefix}_phase_step_std_rad": None}
    values = np.asarray(
        [
            complex(float(row[f"{prefix}_real"]), float(row[f"{prefix}_imag"]))
            for row in rows
        ]
    )
    phase_step = np.angle(values[1:] * np.conjugate(values[:-1]))
    median = float(np.median(phase_step))
    residual = np.angle(np.exp(1j * (phase_step - median)))
    return {
        f"{prefix}_phase_step_median_rad": median,
        f"{prefix}_phase_step_std_rad": float(np.std(residual)),
    }


def summarize(
    forward: list[dict],
    reverse: list[dict],
    pairs: list[dict],
    spectra: list[dict],
    expected_rounds: int | None = None,
) -> dict:
    valid = [row for row in spectra if row.get("valid") is True]
    summary = {
        "schema": "alb_bf_rtcsi_summary_v1",
        "expected_rounds": expected_rounds,
        "forward_rows": len(forward),
        "reverse_rows": len(reverse),
        "paired_rounds": len(pairs),
        "pair_percent": (
            100.0 * len(pairs) / expected_rounds if expected_rounds else None
        ),
        "spectrogram_windows": len(spectra),
        "valid_spectrogram_windows": len(valid),
    }
    summary.update(phase_stability(pairs, "h_ab"))
    summary.update(phase_stability(pairs, "h_ba"))
    summary.update(phase_stability(pairs, "h_rt"))
    if valid:
        summary.update(
            {
                "median_peak_abs_doppler_hz": float(
                    np.median([abs(row["peak_doppler_hz"]) for row in valid])
                ),
                "median_dynamic_band_energy_db": float(
                    np.median([row["dynamic_band_energy_db"] for row in valid])
                ),
            }
        )
    return summary
