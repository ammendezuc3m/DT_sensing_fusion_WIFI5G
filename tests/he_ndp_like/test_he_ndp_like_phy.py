#!/usr/bin/env python3
"""Deterministic checks for the ALB 40 MHz HE NDP-like generator."""

from __future__ import annotations

import struct
import unittest
import zlib

from bf_sensing.he_ndp_like_phy import (
    ALB_CONTROL_BYTES,
    HE_LTF_USED_INDICES,
    build_alb_control,
    build_he_ndp_like_waveform,
    describe_layout,
)


class HeNdpLikePhyTest(unittest.TestCase):
    def test_layout_and_feature_shape(self) -> None:
        layout = describe_layout()
        self.assertEqual(layout["packet_samples"], 5440)
        self.assertEqual(layout["packet_duration_us"], 136.0)
        self.assertEqual(layout["he_ltf_csi_shape"], [8, 242])
        self.assertEqual(len(HE_LTF_USED_INDICES), 242)
        self.assertFalse(layout["strict_ieee_ndp"])

    def test_control_offsets_and_crc(self) -> None:
        control = build_alb_control(
            experiment_id=0x12345678,
            session_id=0x10203040,
            transmitter_id=0x3344,
            receiver_group_id=0x5566,
            packet_counter=0x89ABCDEF,
        )
        self.assertEqual(len(control), ALB_CONTROL_BYTES)
        values = struct.unpack("<4sBBBIIHHII", control)
        self.assertEqual(values[:-1], (
            b"ALBF", 1, 3, 1, 0x12345678, 0x10203040,
            0x3344, 0x5566, 0x89ABCDEF,
        ))
        self.assertEqual(values[-1], zlib.crc32(control[:-4]) & 0xFFFFFFFF)

    def test_counter_changes_control_but_not_length(self) -> None:
        packets = [
            build_he_ndp_like_waveform(
                experiment_id=7,
                session_id=8,
                transmitter_id=1,
                receiver_group_id=0,
                packet_counter=counter,
            )
            for counter in (0, 1)
        ]
        self.assertEqual(packets[0].waveform.size, 5440)
        self.assertEqual(packets[1].waveform.size, 5440)
        self.assertNotEqual(packets[0].mpdu, packets[1].mpdu)


if __name__ == "__main__":
    unittest.main()
