from __future__ import annotations

import unittest

import numpy as np

from src.python.fusion_dataset.nr_ssb_channel import (
    build_reference_grid,
    estimate_ssb_channel,
    generate_nr_pss,
    generate_nr_sss,
    generate_pbch_dmrs,
    pbch_dmrs_indices,
)


class NrSsbChannelTest(unittest.TestCase):
    def test_reference_lengths_and_mapping(self) -> None:
        self.assertEqual(generate_nr_pss(0).shape, (127,))
        self.assertEqual(generate_nr_sss(42).shape, (127,))
        self.assertEqual(generate_pbch_dmrs(42, 0).shape, (144,))
        subcarriers, symbols = pbch_dmrs_indices(42)
        self.assertEqual(subcarriers.shape, (144,))
        self.assertEqual(symbols.shape, (144,))
        reference, mask = build_reference_grid(42, 0)
        self.assertEqual(reference.shape, (240, 4))
        self.assertEqual(int(mask.sum()), 398)

    def test_known_sequence_prefixes(self) -> None:
        np.testing.assert_array_equal(
            generate_nr_pss(0)[:8].real,
            np.array([1, -1, -1, 1, -1, -1, -1, -1]),
        )
        np.testing.assert_array_equal(
            generate_nr_sss(0)[:8].real,
            np.array([1, 1, 1, 1, 1, 1, 1, 1]),
        )
        expected_dmrs = np.array(
            [
                0.70710678 + 0.70710678j,
                0.70710678 + 0.70710678j,
                -0.70710678 - 0.70710678j,
                -0.70710678 + 0.70710678j,
            ],
            dtype=np.complex64,
        )
        np.testing.assert_allclose(
            generate_pbch_dmrs(0, 0)[:4],
            expected_dmrs,
            atol=1e-7,
        )

    def test_detects_cell_ibar_and_flat_channel(self) -> None:
        rng = np.random.default_rng(7)
        ncellid = 42
        ibar_ssb = 3
        reference, mask = build_reference_grid(ncellid, ibar_ssb)
        expected_channel = np.full(
            (240, 4),
            0.7 + 0.2j,
            dtype=np.complex64,
        )
        received = (
            rng.normal(size=(240, 4))
            + 1j * rng.normal(size=(240, 4))
        ).astype(np.complex64) * 0.01
        received[mask] = (expected_channel * reference)[mask]
        estimate = estimate_ssb_channel(
            received,
            nid2=ncellid % 3,
        )
        self.assertEqual(estimate.ncellid, ncellid)
        self.assertEqual(estimate.ibar_ssb, ibar_ssb)
        self.assertGreater(estimate.sss_metric, 0.99)
        np.testing.assert_allclose(
            estimate.channel,
            expected_channel,
            atol=1e-5,
        )


if __name__ == "__main__":
    unittest.main()
