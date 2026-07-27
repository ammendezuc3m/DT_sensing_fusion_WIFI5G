from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.python.fusion_dataset.dataset_postprocess import (
    build_pairs,
    normalize_wifi_rows,
)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


class DatasetPostprocessTest(unittest.TestCase):
    def test_normalizes_wifi_to_common_clock(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features = root / "features.jsonl"
            timings = root / "timings.jsonl"
            anchor = root / "anchor.json"
            write_jsonl(
                features,
                [
                    {"packet_counter": 1, "complex_features": []},
                    {"packet_counter": 2, "complex_features": []},
                ],
            )
            write_jsonl(
                timings,
                [
                    {
                        "packet_counter": 1,
                        "json_finished_steady_ns": 2_000_000,
                        "packet_start_to_json_us": 500,
                    },
                    {
                        "packet_counter": 2,
                        "json_finished_steady_ns": 3_000_000,
                        "packet_start_to_json_us": 250,
                    },
                ],
            )
            anchor.write_text(
                json.dumps(
                    {
                        "schema": "rx_host_clock_anchor_v1",
                        "unix_minus_monotonic_ns": 10_000_000,
                        "sampling_uncertainty_ns": 20,
                    }
                ),
                encoding="utf-8",
            )
            rows, summary = normalize_wifi_rows(
                features,
                timings,
                anchor,
            )
            self.assertEqual(rows[0]["event_monotonic_ns"], 1_500_000)
            self.assertEqual(rows[0]["event_unix_ns"], 11_500_000)
            self.assertEqual(rows[1]["event_monotonic_ns"], 2_750_000)
            self.assertEqual(summary["normalized_rows"], 2)
            self.assertEqual(summary["features_without_timing"], 0)

    def test_pairs_nearest_before_or_after_and_rejects_far_rows(self) -> None:
        wifi = [
            {"event_monotonic_ns": 100_000_000, "packet_counter": 1},
            {"event_monotonic_ns": 200_000_000, "packet_counter": 2},
            {"event_monotonic_ns": 400_000_000, "packet_counter": 3},
        ]
        ssb = [
            {"valid": True, "event_monotonic_ns": 91_000_000, "iteration": 1},
            {"valid": True, "event_monotonic_ns": 206_000_000, "iteration": 2},
        ]
        pairs, summary = build_pairs(
            wifi,
            ssb,
            run_id="run",
            position="P1",
            condition="occupied_static",
            subject_id="subject",
            wifi_path=Path("wifi.jsonl"),
            ssb_path=Path("ssb.jsonl"),
            maximum_delta_ms=30.0,
        )
        self.assertTrue(pairs[0]["valid_pair"])
        self.assertEqual(pairs[0]["temporal_relation"], "ssb_before")
        self.assertEqual(pairs[0]["delta_t_ms"], -9.0)
        self.assertTrue(pairs[1]["valid_pair"])
        self.assertEqual(pairs[1]["temporal_relation"], "ssb_after")
        self.assertEqual(pairs[1]["delta_t_ms"], 6.0)
        self.assertFalse(pairs[2]["valid_pair"])
        self.assertEqual(summary["matched_pairs"], 2)
        self.assertEqual(summary["unmatched_wifi_rows"], 1)

    def test_pairs_different_hosts_using_unix_time(self) -> None:
        wifi = [
            {
                "event_monotonic_ns": 100,
                "event_unix_ns": 1_000_000_000,
                "packet_counter": 1,
            }
        ]
        ssb = [
            {
                "valid": True,
                "event_monotonic_ns": 9_000_000_000,
                "event_unix_ns": 1_006_000_000,
                "iteration": 7,
            }
        ]
        pairs, summary = build_pairs(
            wifi,
            ssb,
            run_id="run",
            position="R5C6",
            condition="occupied_static",
            subject_id="subject",
            wifi_path=Path("wifi.jsonl"),
            ssb_path=Path("ssb.jsonl"),
            maximum_delta_ms=30.0,
            pairing_time_field="event_unix_ns",
        )
        self.assertTrue(pairs[0]["valid_pair"])
        self.assertEqual(pairs[0]["delta_t_ms"], 6.0)
        self.assertEqual(
            pairs[0]["pairing_policy"],
            "nearest_valid_ssb_by_event_unix_ns",
        )
        self.assertEqual(summary["pairing_time_field"], "event_unix_ns")


if __name__ == "__main__":
    unittest.main()
