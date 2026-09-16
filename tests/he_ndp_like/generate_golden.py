#!/usr/bin/env python3
"""Generate deterministic references and an impaired offline capture."""

from pathlib import Path
import json

import numpy as np
from scipy.signal import resample_poly

from bf_sensing.he_ndp_like_phy import (
    SAMPLE_RATE,
    build_he_ndp_like_waveform,
    generate_l_ltf,
    generate_l_stf,
)


ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "tests/golden/references/he_ndp_like_40mhz_preamble_cf32.dat"
CAPTURE = ROOT / "tests/golden/captures/he_ndp_like_40mhz_three_packets_sc16.dat"
TRUTH = ROOT / "tests/golden/captures/he_ndp_like_40mhz_three_packets_truth.json"
RESAMPLED_CAPTURE = ROOT / "tests/golden/captures/he_ndp_like_40mhz_n310_40p96_roundtrip_sc16.dat"
RESAMPLED_TRUTH = ROOT / "tests/golden/captures/he_ndp_like_40mhz_n310_40p96_roundtrip_truth.json"


def write_sc16(path: Path, capture: np.ndarray) -> None:
    """Write a complex capture using the same normalized SC16 convention as RX."""
    peak = float(np.max(np.maximum(np.abs(capture.real), np.abs(capture.imag))))
    scale = 0.75 * 32767.0 / peak
    interleaved = np.empty(2*capture.size, dtype="<i2")
    interleaved[0::2] = np.round(capture.real*scale).astype(np.int16)
    interleaved[1::2] = np.round(capture.imag*scale).astype(np.int16)
    interleaved.tofile(path)


def main() -> None:
    rng = np.random.default_rng(20260910)
    counters = [41, 42, 43]
    starts = [6000, 16000, 26000]
    total = 36000
    cfo_hz = 17300.0
    gain = 0.42 * np.exp(1j * 0.37)
    capture = (
        rng.normal(0.0, 0.002, total) + 1j * rng.normal(0.0, 0.002, total)
    ).astype(np.complex64)
    for counter, start in zip(counters, starts):
        packet = build_he_ndp_like_waveform(
            experiment_id=0x12345678,
            session_id=0x10203040,
            transmitter_id=7,
            receiver_group_id=2,
            packet_counter=counter,
        ).waveform
        n = np.arange(packet.size, dtype=np.float64)
        impaired = gain * packet * np.exp(1j * 2*np.pi*cfo_hz*n/SAMPLE_RATE)
        capture[start:start+packet.size] += impaired.astype(np.complex64)

    preamble = np.concatenate([generate_l_stf(), generate_l_ltf()]).astype(np.complex64)
    REFERENCE.parent.mkdir(parents=True, exist_ok=True)
    CAPTURE.parent.mkdir(parents=True, exist_ok=True)
    preamble.tofile(REFERENCE)
    write_sc16(CAPTURE, capture)
    TRUTH.write_text(json.dumps({
        "sample_rate_hz": SAMPLE_RATE,
        "packet_starts": starts,
        "packet_counters": counters,
        "experiment_id": 0x12345678,
        "session_id": 0x10203040,
        "transmitter_id": 7,
        "receiver_group_id": 2,
        "cfo_hz": cfo_hz,
    }, indent=2) + "\n", encoding="utf-8")

    # With its validated 122.88 MHz master clock, the N310 uses 40.96 Msps.
    # TX therefore resamples by 128/125; sampling the radiated waveform at
    # 40 Msps is the reciprocal 125/128 conversion. This fixture protects
    # that hardware-specific path while preserving 40 MHz PHY numerology.
    roundtrip = (
        rng.normal(0.0, 0.002, total) + 1j * rng.normal(0.0, 0.002, total)
    ).astype(np.complex64)
    for counter, start in zip(counters, starts):
        packet = build_he_ndp_like_waveform(
            experiment_id=0x12345678,
            session_id=0x10203040,
            transmitter_id=7,
            receiver_group_id=2,
            packet_counter=counter,
        ).waveform
        hardware = resample_poly(packet, 128, 125)
        received = resample_poly(hardware, 125, 128)[:packet.size]
        n = np.arange(received.size, dtype=np.float64)
        impaired = gain * received * np.exp(1j * 2*np.pi*cfo_hz*n/SAMPLE_RATE)
        roundtrip[start:start+received.size] += impaired.astype(np.complex64)
    write_sc16(RESAMPLED_CAPTURE, roundtrip)
    RESAMPLED_TRUTH.write_text(TRUTH.read_text(encoding="utf-8"), encoding="utf-8")
    print(REFERENCE)
    print(CAPTURE)
    print(TRUTH)
    print(RESAMPLED_CAPTURE)
    print(RESAMPLED_TRUTH)


if __name__ == "__main__":
    main()
