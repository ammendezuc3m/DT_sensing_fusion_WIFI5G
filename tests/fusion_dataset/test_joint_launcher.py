from __future__ import annotations

import unittest

from tests.fusion_dataset.run_joint_wifi_5g_capture import (
    canonical_position,
)


class JointLauncherTest(unittest.TestCase):
    def test_testbed1_position_is_canonicalized(self) -> None:
        self.assertEqual(
            canonical_position("r5c6", "testbed1"),
            "R5C6",
        )

    def test_testbed1_rejects_blocked_position(self) -> None:
        with self.assertRaisesRegex(ValueError, "blocked"):
            canonical_position("R3C4", "testbed1")

    def test_testbed1_rejects_out_of_range_position(self) -> None:
        with self.assertRaisesRegex(ValueError, "rows 2..8"):
            canonical_position("R9C1", "testbed1")

    def test_other_testbeds_keep_free_form_labels(self) -> None:
        self.assertEqual(
            canonical_position("position north", "future-testbed"),
            "position-north",
        )


if __name__ == "__main__":
    unittest.main()
