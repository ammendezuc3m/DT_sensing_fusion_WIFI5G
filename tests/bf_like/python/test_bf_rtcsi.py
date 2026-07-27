#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np

from src.python.bf_sensing.rtcsi_analysis import (
    RtCsiDopplerConfig,
    analyze_pairs,
    pair_directional_rows,
)
from src.python.bf_sensing.rtcsi_phy import (
    FRAME_SAMPLES,
    build_rtcsi_waveform,
    estimate_frame,
    round_code_phases,
)


class RtCsiPhyTest(unittest.TestCase):
    def test_round_code_covers_14_bits(self) -> None:
        for value in (0, 1, 2, 3, 17, 1023, 16383):
            phases = round_code_phases(value)
            recovered = 0
            reference = phases[0]
            constellation = np.asarray([1.0, 1.0j, -1.0, -1.0j])
            for symbol in range(1, 8):
                code = int(np.argmin(np.abs(phases[symbol] / reference - constellation)))
                recovered |= code << (2 * (symbol - 1))
            self.assertEqual(recovered, value)

    def test_estimator_recovers_round_and_cfo(self) -> None:
        rate = 20e6
        waveform = build_rtcsi_waveform(
            round_index=1234,
            experiment_id=7,
            session_id=1,
            transmitter_id=1,
            receiver_group_id=0,
        )
        delay = 700
        capture = np.zeros(delay + FRAME_SAMPLES + 900, dtype=np.complex64)
        capture[delay : delay + waveform.size] = waveform * np.complex64(
            0.7 * np.exp(0.4j)
        )
        cfo_hz = 6200.0
        capture *= np.exp(
            2j * np.pi * cfo_hz * np.arange(capture.size) / rate
        ).astype(np.complex64)
        rng = np.random.default_rng(3)
        capture += (
            0.0005
            * (rng.standard_normal(capture.size) + 1j * rng.standard_normal(capture.size))
        ).astype(np.complex64)
        estimate = estimate_frame(capture, sample_rate_hz=rate)
        self.assertIsNotNone(estimate)
        assert estimate is not None
        self.assertEqual(estimate.round_index, 1234)
        self.assertLess(abs(estimate.cfo_hz - cfo_hz), 80.0)
        self.assertEqual(estimate.csi.shape, (8, 52))
        self.assertGreater(estimate.metric, 0.5)

    def test_pair_product_cancels_opposite_phase(self) -> None:
        forward = []
        reverse = []
        true_channel = 0.8 * np.exp(0.3j)
        for counter in range(160):
            nuisance = 0.07 * counter
            motion = 0.08 * np.exp(2j * np.pi * 6.0 * counter * 0.02)
            channel = true_channel + motion
            ab = channel * np.exp(1j * nuisance)
            ba = channel * np.exp(-1j * nuisance)
            common = {
                "round_index": counter,
                "cfo_hz": 0.0,
                "snr_proxy_db": 30.0,
                "observed_unix_ns": counter,
            }
            forward.append(
                {**common, "h0_real": ab.real, "h0_imag": ab.imag}
            )
            reverse.append(
                {**common, "h0_real": ba.real, "h0_imag": ba.imag}
            )
        pairs = pair_directional_rows(forward, reverse)
        spectra = analyze_pairs(
            pairs,
            RtCsiDopplerConfig(
                round_period_ms=20.0,
                window_rounds=128,
                hop_rounds=10,
                maximum_abs_doppler_hz=24.0,
            ),
        )
        valid = [row for row in spectra if row.get("valid") is True]
        self.assertTrue(valid)
        self.assertLess(abs(abs(valid[0]["peak_doppler_hz"]) - 6.0), 0.5)


if __name__ == "__main__":
    unittest.main()
