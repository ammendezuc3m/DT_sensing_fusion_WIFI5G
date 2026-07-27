#!/usr/bin/env python3
"""PHY helpers for a half-duplex BF-like round-trip CSI experiment.

This module does not alter the existing BF-like waveform.  It builds the same
Golay52 frame and applies a unit-magnitude QPSK code to BF-LTF symbols 1..7.
Those seven phases carry a 14-bit round number while preserving every Golay
symbol up to a constant phase.  The code lets two independent capture files be
paired even when requests or responses are lost.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .bf_like_phy import (
    BF_DATA_OFDM_SYMBOLS,
    BF_SIG_OFDM_SYMBOLS,
    BF_STF_OFDM_SYMBOLS,
    DEFAULT_GUARD_SAMPLES,
    GOLAY52_PROFILE_ID,
    GOLAY52_TRAINING_SEQUENCE_ID,
    NUM_BF_LTF,
    BfData,
    bf_ltf_subcarrier_values,
    build_bf_like_waveform,
)
from ..wifi_sensing.wifi_legacy_ofdm import (
    ACTIVE_SUBCARRIERS,
    FFT_SIZE,
    SAMPLE_RATE,
    generate_l_ltf,
    generate_l_stf,
)


SCHEMA = "alb_bf_rtcsi_directional_v1"
ROUND_CODE_BITS = 14
ROUND_CODE_MODULUS = 1 << ROUND_CODE_BITS
OFDM_SYMBOL_SAMPLES = 80
L_STF_SAMPLES = 160
L_LTF_SAMPLES = 160
L_SIG_SAMPLES = 80
BF_SIG_SAMPLES = BF_SIG_OFDM_SYMBOLS * OFDM_SYMBOL_SAMPLES
BF_STF_SAMPLES = BF_STF_OFDM_SYMBOLS * OFDM_SYMBOL_SAMPLES
BF_LTF_OFFSET = (
    DEFAULT_GUARD_SAMPLES
    + L_STF_SAMPLES
    + L_LTF_SAMPLES
    + L_SIG_SAMPLES
    + BF_SIG_SAMPLES
    + BF_STF_SAMPLES
)
FRAME_SAMPLES = (
    DEFAULT_GUARD_SAMPLES
    + L_STF_SAMPLES
    + L_LTF_SAMPLES
    + L_SIG_SAMPLES
    + BF_SIG_SAMPLES
    + BF_STF_SAMPLES
    + NUM_BF_LTF * OFDM_SYMBOL_SAMPLES
    + BF_DATA_OFDM_SYMBOLS * OFDM_SYMBOL_SAMPLES
    + DEFAULT_GUARD_SAMPLES
)
_QPSK_PHASES = np.asarray([1.0, 1.0j, -1.0, -1.0j], dtype=np.complex64)


@dataclass(frozen=True)
class FrameEstimate:
    frame_start: int
    metric: float
    cfo_hz: float
    snr_proxy_db: float
    round_index: int
    round_code_error_rad: float
    csi: np.ndarray
    h0: complex


def round_code_phases(round_index: int) -> np.ndarray:
    """Return one reference phase and seven QPSK phases (14 payload bits)."""
    value = int(round_index) % ROUND_CODE_MODULUS
    phases = np.ones(NUM_BF_LTF, dtype=np.complex64)
    for symbol in range(1, NUM_BF_LTF):
        phases[symbol] = _QPSK_PHASES[(value >> (2 * (symbol - 1))) & 0x3]
    return phases


def apply_round_code(waveform: np.ndarray, round_index: int) -> np.ndarray:
    output = np.asarray(waveform, dtype=np.complex64).copy()
    phases = round_code_phases(round_index)
    for symbol, phase in enumerate(phases):
        begin = BF_LTF_OFFSET + symbol * OFDM_SYMBOL_SAMPLES
        output[begin : begin + OFDM_SYMBOL_SAMPLES] *= phase
    return output


def build_rtcsi_waveform(
    *,
    round_index: int,
    experiment_id: int,
    session_id: int,
    transmitter_id: int,
    receiver_group_id: int,
    center_frequency_hz: float = 2.462e9,
    sample_rate_hz: float = SAMPLE_RATE,
    bandwidth_hz: float = 20e6,
    tx_gain_db: float = 45.0,
    amplitude: float = 0.45,
) -> np.ndarray:
    data = BfData(
        experiment_id=int(experiment_id),
        session_id=int(session_id),
        transmitter_id=int(transmitter_id),
        receiver_group_id=int(receiver_group_id),
        packet_counter=int(round_index),
        sounding_index=int(round_index) & 0xFFFF,
        training_sequence_id=GOLAY52_TRAINING_SEQUENCE_ID,
        center_frequency_hz=int(round(center_frequency_hz)),
        sample_rate_hz=int(round(sample_rate_hz)),
        bandwidth_hz=int(round(bandwidth_hz)),
        tx_gain_db_x100=int(round(tx_gain_db * 100.0)),
    )
    waveform, _, _ = build_bf_like_waveform(
        data,
        profile_id=GOLAY52_PROFILE_ID,
        training_sequence_id=GOLAY52_TRAINING_SEQUENCE_ID,
    )
    waveform = apply_round_code(waveform, round_index)
    peak = float(np.max(np.abs(waveform)))
    if peak <= 0:
        raise ValueError("BF-like RTCSI waveform has zero amplitude")
    return (waveform * np.float32(amplitude / peak)).astype(np.complex64)


def _normalized_match(samples: np.ndarray, template: np.ndarray) -> tuple[int, float]:
    """Find a template after first reducing the search to the strongest burst."""
    samples = np.asarray(samples, dtype=np.complex64).reshape(-1)
    if samples.size < template.size:
        raise ValueError("capture is shorter than the matching template")
    short = 64
    power = np.abs(samples) ** 2
    cumulative = np.concatenate(([0.0], np.cumsum(power, dtype=np.float64)))
    smooth = cumulative[short:] - cumulative[:-short]
    strongest = int(np.argmax(smooth)) + short // 2
    lower = max(0, strongest - FRAME_SAMPLES)
    upper = min(samples.size, strongest + FRAME_SAMPLES)
    region = samples[lower:upper]
    if region.size < template.size:
        lower = 0
        upper = samples.size
        region = samples
    correlation = np.abs(np.correlate(region, template, mode="valid"))
    local = int(np.argmax(correlation))
    segment = region[local : local + template.size]
    denominator = math.sqrt(
        max(
            float(np.vdot(segment, segment).real)
            * float(np.vdot(template, template).real),
            np.finfo(np.float64).tiny,
        )
    )
    return lower + local, float(correlation[local] / denominator)


def interpolate_central_csi(csi: np.ndarray) -> complex:
    """Interpolate the unused DC subcarrier from subcarriers -5..-1,+1..+5.

    The amplitude follows the RMS conditioning used in the reference paper.
    A linear fit to unwrapped phase is evaluated at subcarrier zero.
    """
    values = np.asarray(csi, dtype=np.complex128).reshape(-1)
    if values.size != ACTIVE_SUBCARRIERS.size:
        raise ValueError("CSI must contain exactly 52 active subcarriers")
    selected_sc = np.asarray([-5, -4, -3, -2, -1, 1, 2, 3, 4, 5])
    lookup = {int(sc): values[i] for i, sc in enumerate(ACTIVE_SUBCARRIERS)}
    selected = np.asarray([lookup[int(sc)] for sc in selected_sc])
    amplitude = math.sqrt(float(np.mean(np.abs(selected) ** 2)))
    phase = np.unwrap(np.angle(selected))
    slope, intercept = np.polyfit(selected_sc.astype(np.float64), phase, 1)
    del slope
    return complex(amplitude * np.exp(1j * intercept))


def estimate_frame(
    samples: np.ndarray,
    *,
    sample_rate_hz: float = SAMPLE_RATE,
    minimum_metric: float = 0.18,
) -> FrameEstimate | None:
    """Detect one BF-like frame, estimate CFO and recover 8x52 BF-LTF CSI."""
    samples = np.asarray(samples, dtype=np.complex64).reshape(-1)
    if samples.size < FRAME_SAMPLES:
        return None
    preamble_reference = np.concatenate(
        (generate_l_stf(), generate_l_ltf())
    ).astype(np.complex64)
    try:
        packet_start, metric = _normalized_match(samples, preamble_reference)
    except ValueError:
        return None
    if metric < minimum_metric:
        return None
    frame_start = packet_start - DEFAULT_GUARD_SAMPLES
    if frame_start < 0 or frame_start + FRAME_SAMPLES > samples.size:
        return None

    stf = samples[packet_start : packet_start + 144]
    coarse_phase = float(np.angle(np.vdot(stf[:128], stf[16:144])))
    coarse_cfo_hz = (
        coarse_phase * float(sample_rate_hz) / (2.0 * np.pi * 16.0)
    )
    preamble = samples[packet_start : packet_start + 320].astype(np.complex128)
    preamble *= np.exp(
        -2j
        * np.pi
        * coarse_cfo_hz
        * np.arange(preamble.size, dtype=np.float64)
        / float(sample_rate_hz)
    )
    l_ltf = preamble[L_STF_SAMPLES : L_STF_SAMPLES + L_LTF_SAMPLES]
    first = l_ltf[32:96]
    second = l_ltf[96:160]
    fine_phase = float(np.angle(np.vdot(first, second)))
    fine_cfo_hz = (
        fine_phase * float(sample_rate_hz) / (2.0 * np.pi * FFT_SIZE)
    )
    cfo_hz = coarse_cfo_hz + fine_cfo_hz

    frame = samples[frame_start : frame_start + FRAME_SAMPLES].astype(np.complex128)
    time_index = np.arange(frame.size, dtype=np.float64)
    frame *= np.exp(-2j * np.pi * cfo_hz * time_index / float(sample_rate_hz))

    corrected_ltf = frame[
        DEFAULT_GUARD_SAMPLES + L_STF_SAMPLES :
        DEFAULT_GUARD_SAMPLES + L_STF_SAMPLES + L_LTF_SAMPLES
    ]
    ltf_first = corrected_ltf[32:96]
    ltf_second = corrected_ltf[96:160]
    signal_power = float(np.mean(np.abs(0.5 * (ltf_first + ltf_second)) ** 2))
    error_power = float(np.mean(np.abs(ltf_first - ltf_second) ** 2) / 2.0)
    snr_proxy_db = 10.0 * math.log10(
        max(signal_power, 1.0e-15) / max(error_power, 1.0e-15)
    )

    known_bins = np.mod(ACTIVE_SUBCARRIERS, FFT_SIZE)
    raw_estimates = []
    for symbol in range(NUM_BF_LTF):
        begin = BF_LTF_OFFSET + symbol * OFDM_SYMBOL_SAMPLES
        time_symbol = frame[begin + 16 : begin + 80]
        received_frequency = np.fft.fft(time_symbol, n=FFT_SIZE)
        known = bf_ltf_subcarrier_values(
            GOLAY52_PROFILE_ID,
            GOLAY52_TRAINING_SEQUENCE_ID,
            symbol,
        )
        raw_estimates.append(received_frequency[known_bins] / known)
    raw = np.stack(raw_estimates)

    reference = raw[0]
    decoded_symbols = []
    phase_errors = []
    round_index = 0
    for symbol in range(1, NUM_BF_LTF):
        relative = np.vdot(reference, raw[symbol])
        observed_phase = float(np.angle(relative))
        distances = np.abs(
            np.angle(np.exp(1j * (observed_phase - np.angle(_QPSK_PHASES))))
        )
        code = int(np.argmin(distances))
        round_index |= code << (2 * (symbol - 1))
        decoded_symbols.append(_QPSK_PHASES[code])
        phase_errors.append(float(distances[code]))
    phases = np.asarray([1.0 + 0.0j, *decoded_symbols], dtype=np.complex128)
    corrected = raw / phases[:, None]
    csi = np.mean(corrected, axis=0).astype(np.complex64)
    h0 = interpolate_central_csi(csi)
    return FrameEstimate(
        frame_start=frame_start,
        metric=metric,
        cfo_hz=cfo_hz,
        snr_proxy_db=snr_proxy_db,
        round_index=round_index,
        round_code_error_rad=float(np.mean(phase_errors)),
        csi=corrected.astype(np.complex64),
        h0=h0,
    )


def estimate_to_json(
    estimate: FrameEstimate,
    *,
    direction: str,
    frame_device_time_s: float | None,
    observed_unix_ns: int,
) -> dict:
    flattened = estimate.csi.reshape(-1)
    return {
        "schema": SCHEMA,
        "direction": direction,
        "round_index": estimate.round_index,
        "frame_start_sample": estimate.frame_start,
        "frame_device_time_s": frame_device_time_s,
        "observed_unix_ns": int(observed_unix_ns),
        "detector_metric": estimate.metric,
        "cfo_hz": estimate.cfo_hz,
        "snr_proxy_db": estimate.snr_proxy_db,
        "round_code_error_rad": estimate.round_code_error_rad,
        "h0_real": float(estimate.h0.real),
        "h0_imag": float(estimate.h0.imag),
        "bf_ltf_csi_shape": [NUM_BF_LTF, int(ACTIVE_SUBCARRIERS.size)],
        "bf_ltf_csi_interleaved": [
            component
            for value in flattened
            for component in (float(value.real), float(value.imag))
        ],
    }
