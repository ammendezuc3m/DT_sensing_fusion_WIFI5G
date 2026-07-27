#!/usr/bin/env python3

from __future__ import annotations

import unittest

import numpy as np

from src.python.bf_sensing.doppler_motion import (
    CsiPacket,
    DopplerConfig,
    analyze_window,
    build_calibration,
    iter_windows,
)
from src.python.bf_sensing.bf_doppler_online import (
    apply_decision_metric,
    compact_line,
)
from src.python.bf_sensing.time_doppler import (
    TimeDopplerConfig,
    analyze_time_doppler,
    compact_spectrum_line,
)


def synthetic_packets(
    count: int,
    *,
    seed: int,
    motion_hz: float | None = None,
    missing_every: int | None = None,
) -> list[CsiPacket]:
    rng = np.random.default_rng(seed)
    carriers = np.arange(52, dtype=np.float64)
    static = (1.0 + 0.15 * np.cos(2 * np.pi * carriers / 17.0)) * np.exp(
        1j * (0.03 * carriers + 0.2 * np.sin(carriers / 8.0))
    )
    packets = []
    for counter in range(count):
        if missing_every and counter % missing_every == missing_every // 2:
            continue
        time_s = counter * 0.010
        hardware_phase = 0.37 * counter + 0.01 * np.sin(counter / 7.0)
        channel = static.copy()
        if motion_hz is not None:
            dynamic = 0.16 * np.exp(
                1j
                * (
                    2 * np.pi * motion_hz * time_s
                    + 0.21 * carriers
                    + 0.25 * np.sin(carriers / 5.0)
                )
            )
            channel = channel + dynamic
        noise = 0.002 * (
            rng.standard_normal(52) + 1j * rng.standard_normal(52)
        )
        packets.append(
            CsiPacket(
                packet_counter=counter,
                sample_offset=counter * 200_000,
                sample_rate_hz=20_000_000.0,
                center_frequency_hz=2_462_000_000.0,
                snr_db=25.0,
                cfo_hz=1500.0,
                csi=((channel + noise) * np.exp(1j * hardware_phase)).astype(
                    np.complex64
                ),
            )
        )
    return packets


class DopplerMotionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = DopplerConfig(
            period_ms=10.0,
            window_packets=128,
            hop_packets=25,
            minimum_doppler_hz=1.0,
            maximum_doppler_hz=40.0,
            maximum_missing_fraction=0.20,
        )

    def test_calibrated_detector_separates_static_and_motion(self) -> None:
        calibration_packets = synthetic_packets(800, seed=1)
        uncalibrated = list(iter_windows(calibration_packets, self.config))
        calibration = build_calibration(
            uncalibrated,
            self.config,
            "synthetic-empty",
            minimum_margin_db=1.0,
        )
        static = list(
            iter_windows(synthetic_packets(400, seed=2), self.config, calibration)
        )
        moving = list(
            iter_windows(
                synthetic_packets(400, seed=3, motion_hz=8.0),
                self.config,
                calibration,
            )
        )
        self.assertTrue(static)
        self.assertTrue(moving)
        self.assertLessEqual(
            sum(row["instant_decision"] == "MOTION" for row in static), 1
        )
        self.assertGreaterEqual(
            sum(row["instant_decision"] == "MOTION" for row in moving),
            int(0.9 * len(moving)),
        )
        self.assertTrue(all(abs(row["peak_doppler_hz"] - 8.0) < 1.0 for row in moving))

    def test_missing_packets_are_interpolated_using_counter(self) -> None:
        packets = synthetic_packets(160, seed=4, motion_hz=6.0, missing_every=10)
        decision = analyze_window(packets, 0, self.config)
        self.assertTrue(decision["valid"])
        self.assertGreater(decision["missing_packets"], 0)
        self.assertAlmostEqual(decision["period_mean_ms"], 10.0, places=9)
        self.assertEqual(decision["instant_decision"], "UNCALIBRATED")

    def test_window_is_rejected_when_loss_is_too_high(self) -> None:
        packets = synthetic_packets(160, seed=5, missing_every=2)
        decision = analyze_window(packets, 0, self.config)
        self.assertFalse(decision["valid"])
        self.assertEqual(decision["instant_decision"], "INVALID")

    def test_live_metric_ignores_phase_only_false_positive(self) -> None:
        decision = {
            "instant_decision": "MOTION",
            "motion_score_db": 4.5,
            "metric_margins_db": {
                "amplitude_common_energy_db": -2.0,
                "amplitude_shape_energy_db": -1.8,
                "phase_residual_energy_db": 4.5,
            },
        }
        apply_decision_metric(decision, "amplitude_shape_energy_db")
        self.assertEqual(decision["aggregate_instant_decision"], "MOTION")
        self.assertEqual(decision["instant_decision"], "NO_MOTION")
        self.assertAlmostEqual(decision["decision_score_db"], -1.8)

    def test_compact_live_line_contains_state_score_and_quality(self) -> None:
        decision = {
            "end_counter": 127,
            "period_ms": 10.0,
            "missing_fraction": 0.125,
            "received_packets": 112,
            "expected_packets": 128,
            "valid": True,
            "decision_score_db": 1.25,
            "peak_doppler_hz": 7.8125,
            "instant_decision": "MOTION",
            "decision": "MOTION",
        }
        line = compact_line(decision)
        self.assertIn("t=  1.27s", line)
        self.assertIn("instant=MOTION", line)
        self.assertIn("score= +1.25 dB", line)
        self.assertIn("loss= 12.5%", line)

    def test_time_doppler_finds_synthetic_motion_frequency(self) -> None:
        config = TimeDopplerConfig(period_ms=10.0, window_packets=128)
        row = analyze_time_doppler(
            synthetic_packets(128, seed=9, motion_hz=8.0), 127, config
        )
        self.assertTrue(row["valid"])
        self.assertLess(abs(abs(row["peak_doppler_hz"]) - 8.0), 1.0)
        self.assertGreater(row["peak_relative_db"], 3.0)
        line = compact_spectrum_line(row)
        self.assertIn("-40 Hz", line)
        self.assertIn("+40 Hz", line)

    def test_time_doppler_accepts_missing_window_boundaries(self) -> None:
        config = TimeDopplerConfig(period_ms=10.0, window_packets=128)
        packets = synthetic_packets(128, seed=10, motion_hz=6.0)[5:-5]
        row = analyze_time_doppler(packets, 127, config)
        self.assertTrue(row["valid"])
        self.assertEqual(row["received_packets"], 118)
        self.assertGreaterEqual(row["max_gap_packets"], 5)


if __name__ == "__main__":
    unittest.main()
