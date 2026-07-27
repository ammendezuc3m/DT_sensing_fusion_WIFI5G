#!/usr/bin/env python3
"""Physics-first Doppler motion features for ALB BF-like CSI captures.

This module deliberately detects motion, not human presence.  An empty room
and a perfectly stationary person are both expected to produce NO_MOTION.
The detector is calibrated with an empty/static capture and then compares
slow-time Doppler-band energy against that measured noise floor.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np


SCHEMA = "alb_bf_doppler_motion_v1"
CALIBRATION_SCHEMA = "alb_bf_doppler_calibration_v1"
METRIC_NAMES = (
    "amplitude_common_energy_db",
    "amplitude_shape_energy_db",
    "phase_residual_energy_db",
)


@dataclass(frozen=True)
class DopplerConfig:
    period_ms: float = 10.0
    window_packets: int = 128
    hop_packets: int = 25
    minimum_doppler_hz: float = 1.0
    maximum_doppler_hz: float = 40.0
    maximum_missing_fraction: float = 0.20

    @property
    def slow_time_rate_hz(self) -> float:
        return 1000.0 / self.period_ms

    def validate(self) -> None:
        if self.period_ms <= 0:
            raise ValueError("period_ms must be positive")
        if self.window_packets < 16:
            raise ValueError("window_packets must be at least 16")
        if self.hop_packets < 1:
            raise ValueError("hop_packets must be positive")
        nyquist = self.slow_time_rate_hz / 2.0
        if not 0 < self.minimum_doppler_hz < self.maximum_doppler_hz <= nyquist:
            raise ValueError(
                "Doppler band must satisfy 0 < minimum < maximum <= Nyquist"
            )
        if not 0 <= self.maximum_missing_fraction < 1:
            raise ValueError("maximum_missing_fraction must be in [0,1)")


@dataclass(frozen=True)
class CsiPacket:
    packet_counter: int
    sample_offset: int
    sample_rate_hz: float
    center_frequency_hz: float
    snr_db: float
    cfo_hz: float
    csi: np.ndarray


def _complex_array(values: Sequence[object]) -> np.ndarray:
    output = np.empty(len(values), dtype=np.complex64)
    for index, value in enumerate(values):
        if isinstance(value, dict):
            output[index] = complex(float(value["real"]), float(value["imag"]))
        elif isinstance(value, (list, tuple)) and len(value) == 2:
            output[index] = complex(float(value[0]), float(value[1]))
        else:
            raise ValueError(f"unsupported complex value at index {index}")
    return output


def packet_from_json_object(obj: dict) -> CsiPacket | None:
    """Parse one BF-like FeatureFrame, returning None for unrelated rows."""
    if obj.get("feature_name") != "bf_ltf_csi":
        return None
    if obj.get("valid", True) is not True:
        return None
    shape = tuple(int(value) for value in obj.get("feature_shape", ()))
    if shape != (8, 52):
        raise ValueError(f"expected feature_shape [8,52], got {shape!r}")
    values = _complex_array(obj.get("complex_features", ()))
    if values.size != 8 * 52:
        raise ValueError(f"expected 416 complex CSI values, got {values.size}")
    csi_8x52 = values.reshape(8, 52)
    # The receiver already aligns the common phase of the eight BF-LTFs.
    # Averaging them improves SNR and leaves one slow-time CSI vector/packet.
    csi = np.mean(csi_8x52, axis=0, dtype=np.complex128).astype(np.complex64)
    return CsiPacket(
        packet_counter=int(obj["packet_counter"]),
        sample_offset=int(obj["sample_offset"]),
        sample_rate_hz=float(obj["sample_rate_hz"]),
        center_frequency_hz=float(obj["center_frequency_hz"]),
        snr_db=float(obj.get("snr_db", math.nan)),
        cfo_hz=float(obj.get("cfo_hz", math.nan)),
        csi=csi,
    )


def iter_jsonl_packets(path: Path) -> Iterator[CsiPacket]:
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                packet = packet_from_json_object(obj)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise ValueError(f"{path}:{line_number}: {error}") from error
            if packet is not None:
                yield packet


def _percentile(values: Sequence[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), percentile))


def _band_spectrum(
    signal: np.ndarray,
    sample_rate_hz: float,
    minimum_hz: float,
    maximum_hz: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return frequencies, mean channel power spectrum and band energy dB."""
    if signal.ndim == 1:
        signal = signal[:, None]
    signal = np.asarray(signal, dtype=np.float64)
    signal = signal - np.mean(signal, axis=0, keepdims=True)
    window = np.hanning(signal.shape[0]).astype(np.float64)
    transformed = np.fft.rfft(signal * window[:, None], axis=0)
    normalization = max(float(np.sum(window * window)), np.finfo(float).eps)
    power = np.mean(np.abs(transformed) ** 2 / normalization, axis=1)
    frequencies = np.fft.rfftfreq(signal.shape[0], d=1.0 / sample_rate_hz)
    selected = (frequencies >= minimum_hz) & (frequencies <= maximum_hz)
    if not np.any(selected):
        raise ValueError("configured Doppler band contains no FFT bins")
    band_power = float(np.mean(power[selected]))
    energy_db = 10.0 * math.log10(max(band_power, np.finfo(float).tiny))
    return frequencies[selected], power[selected], energy_db


def _phase_residual(csi: np.ndarray) -> np.ndarray:
    """Remove packet-common phase and linear subcarrier phase slope.

    Those two components are strongly contaminated by independent TX/RX LOs,
    CFO/SFO and packet timing.  The remaining frequency-selective phase still
    captures changes in dynamic multipath, but is not an absolute radar phase.
    """
    phase = np.unwrap(np.angle(csi), axis=1)
    x = np.linspace(-1.0, 1.0, phase.shape[1], dtype=np.float64)
    x_centered = x - np.mean(x)
    denominator = float(np.sum(x_centered * x_centered))
    intercept = np.mean(phase, axis=1, keepdims=True)
    slope = np.sum((phase - intercept) * x_centered[None, :], axis=1) / denominator
    residual = phase - intercept - slope[:, None] * x_centered[None, :]
    return np.unwrap(residual, axis=0)


def _interpolate_window(
    packets: Sequence[CsiPacket],
    start_counter: int,
    config: DopplerConfig,
) -> tuple[np.ndarray, dict] | tuple[None, dict]:
    end_counter = start_counter + config.window_packets - 1
    by_counter = {
        packet.packet_counter: packet
        for packet in packets
        if start_counter <= packet.packet_counter <= end_counter
    }
    received = len(by_counter)
    missing = config.window_packets - received
    missing_fraction = missing / config.window_packets
    diagnostics = {
        "start_counter": start_counter,
        "end_counter": end_counter,
        "expected_packets": config.window_packets,
        "received_packets": received,
        "missing_packets": missing,
        "missing_fraction": missing_fraction,
    }
    if (
        received < 2
        or start_counter not in by_counter
        or end_counter not in by_counter
        or missing_fraction > config.maximum_missing_fraction
    ):
        diagnostics["valid"] = False
        diagnostics["invalid_reason"] = "missing_or_unbounded_window"
        return None, diagnostics

    counters = np.asarray(sorted(by_counter), dtype=np.float64)
    target = np.arange(start_counter, end_counter + 1, dtype=np.float64)
    observed = np.stack([by_counter[int(counter)].csi for counter in counters])
    interpolated = np.empty((config.window_packets, 52), dtype=np.complex128)
    for carrier in range(52):
        interpolated[:, carrier] = np.interp(
            target, counters, observed[:, carrier].real
        ) + 1j * np.interp(target, counters, observed[:, carrier].imag)

    ordered = [by_counter[int(counter)] for counter in counters]
    normalized_periods_ms = []
    for previous, current in zip(ordered, ordered[1:]):
        counter_delta = current.packet_counter - previous.packet_counter
        sample_delta = current.sample_offset - previous.sample_offset
        if counter_delta > 0 and sample_delta > 0:
            normalized_periods_ms.append(
                sample_delta / previous.sample_rate_hz * 1000.0 / counter_delta
            )
    diagnostics.update(
        {
            "valid": True,
            "interpolated_packets": missing,
            "period_mean_ms": float(np.mean(normalized_periods_ms)),
            "period_std_ms": float(np.std(normalized_periods_ms)),
            "snr_mean_db": float(np.nanmean([packet.snr_db for packet in ordered])),
            "cfo_mean_hz": float(np.nanmean([packet.cfo_hz for packet in ordered])),
            "center_frequency_hz": ordered[0].center_frequency_hz,
            "first_sample_offset": ordered[0].sample_offset,
            "last_sample_offset": ordered[-1].sample_offset,
        }
    )
    return interpolated, diagnostics


def analyze_window(
    packets: Sequence[CsiPacket],
    start_counter: int,
    config: DopplerConfig,
    calibration: dict | None = None,
) -> dict:
    csi, diagnostics = _interpolate_window(packets, start_counter, config)
    output = {
        "schema": SCHEMA,
        **diagnostics,
        "period_ms": config.period_ms,
        "slow_time_rate_hz": config.slow_time_rate_hz,
        "window_packets": config.window_packets,
        "window_duration_s": config.window_packets / config.slow_time_rate_hz,
        "doppler_band_hz": [
            config.minimum_doppler_hz,
            config.maximum_doppler_hz,
        ],
    }
    if csi is None:
        output.update({"instant_decision": "INVALID", "motion_score_db": None})
        return output

    amplitude_db = 20.0 * np.log10(np.maximum(np.abs(csi), 1.0e-12))
    amplitude_common = np.median(amplitude_db, axis=1)
    amplitude_shape = amplitude_db - amplitude_common[:, None]
    phase_residual = _phase_residual(csi)

    amp_common_f, amp_common_p, amp_common_db = _band_spectrum(
        amplitude_common,
        config.slow_time_rate_hz,
        config.minimum_doppler_hz,
        config.maximum_doppler_hz,
    )
    _, amp_shape_p, amp_shape_db = _band_spectrum(
        amplitude_shape,
        config.slow_time_rate_hz,
        config.minimum_doppler_hz,
        config.maximum_doppler_hz,
    )
    _, phase_p, phase_db = _band_spectrum(
        phase_residual,
        config.slow_time_rate_hz,
        config.minimum_doppler_hz,
        config.maximum_doppler_hz,
    )
    metrics = {
        "amplitude_common_energy_db": amp_common_db,
        "amplitude_shape_energy_db": amp_shape_db,
        "phase_residual_energy_db": phase_db,
    }
    normalized_spectra = []
    for spectrum in (amp_common_p, amp_shape_p, phase_p):
        total = max(float(np.sum(spectrum)), np.finfo(float).tiny)
        normalized_spectra.append(spectrum / total)
    combined_spectrum = np.mean(np.stack(normalized_spectra), axis=0)
    peak_index = int(np.argmax(combined_spectrum))
    output.update(
        {
            "metrics": metrics,
            "peak_doppler_hz": float(amp_common_f[peak_index]),
        }
    )

    if calibration is None:
        output.update({"instant_decision": "UNCALIBRATED", "motion_score_db": None})
        return output
    validate_calibration(calibration, config)
    margins = {
        name: metrics[name] - float(calibration["metrics"][name]["threshold_db"])
        for name in METRIC_NAMES
    }
    motion_score_db = max(margins.values())
    output.update(
        {
            "calibration_id": calibration.get("calibration_id"),
            "metric_margins_db": margins,
            "motion_score_db": motion_score_db,
            "instant_decision": "MOTION" if motion_score_db > 0 else "NO_MOTION",
        }
    )
    return output


def iter_windows(
    packets: Sequence[CsiPacket],
    config: DopplerConfig,
    calibration: dict | None = None,
) -> Iterator[dict]:
    if not packets:
        return
    first = min(packet.packet_counter for packet in packets)
    last = max(packet.packet_counter for packet in packets)
    final_start = last - config.window_packets + 1
    for start in range(first, final_start + 1, config.hop_packets):
        yield analyze_window(packets, start, config, calibration)


def build_calibration(
    decisions: Sequence[dict],
    config: DopplerConfig,
    calibration_id: str,
    threshold_sigma: float = 3.0,
    minimum_margin_db: float = 3.0,
) -> dict:
    valid = [row for row in decisions if row.get("valid") and "metrics" in row]
    if len(valid) < 8:
        raise ValueError(
            f"at least 8 valid empty/static windows are required, got {len(valid)}"
        )
    metrics = {}
    for name in METRIC_NAMES:
        values = np.asarray([row["metrics"][name] for row in valid], dtype=np.float64)
        median = float(np.median(values))
        mad = float(np.median(np.abs(values - median)))
        robust_sigma = 1.4826 * mad
        p99 = _percentile(values, 99.0)
        threshold = max(
            p99 + minimum_margin_db,
            median + threshold_sigma * robust_sigma,
        )
        metrics[name] = {
            "median_db": median,
            "mad_db": mad,
            "robust_sigma_db": robust_sigma,
            "p99_db": p99,
            "threshold_db": threshold,
        }
    return {
        "schema": CALIBRATION_SCHEMA,
        "calibration_id": calibration_id,
        "meaning": "empty_or_stationary_motion_noise_floor",
        "window_count": len(valid),
        "config": asdict(config),
        "threshold_sigma": threshold_sigma,
        "minimum_margin_db": minimum_margin_db,
        "metrics": metrics,
    }


def validate_calibration(calibration: dict, config: DopplerConfig) -> None:
    if calibration.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError("unsupported Doppler calibration schema")
    stored = calibration.get("config", {})
    fields = (
        "period_ms",
        "window_packets",
        "minimum_doppler_hz",
        "maximum_doppler_hz",
    )
    for name in fields:
        if not math.isclose(float(stored[name]), float(getattr(config, name))):
            raise ValueError(
                f"calibration {name}={stored[name]} does not match analysis "
                f"{name}={getattr(config, name)}"
            )
    for name in METRIC_NAMES:
        if name not in calibration.get("metrics", {}):
            raise ValueError(f"calibration lacks metric {name}")


def load_calibration(path: Path) -> dict:
    calibration = json.loads(path.read_text(encoding="utf-8"))
    if calibration.get("schema") != CALIBRATION_SCHEMA:
        raise ValueError(f"{path} is not a {CALIBRATION_SCHEMA} document")
    return calibration


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as target:
        for row in rows:
            target.write(json.dumps(row, sort_keys=True) + "\n")
            count += 1
    return count
