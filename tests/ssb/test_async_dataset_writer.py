from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


SSB_DIR = (
    Path(__file__).resolve().parents[2] / "src" / "python" / "ssb_python"
)
sys.path.insert(0, str(SSB_DIR))

from async_dataset_writer import AsyncDatasetWriter  # noqa: E402


def test_writer_preserves_order_and_binary_offsets(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "samples.jsonl"
    binary_path = tmp_path / "samples.cf32"

    with AsyncDatasetWriter(
        jsonl_path,
        truncate=True,
        binary_paths={"samples": binary_path},
        max_pending=2,
        flush_every=1,
    ) as writer:
        for iteration in range(3):
            writer.submit(
                {
                    "iteration": iteration,
                    "samples": {"byte_offset": 0},
                },
                {
                    "samples": np.asarray(
                        [iteration + 1j], dtype=np.complex64
                    )
                },
            )

    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert [row["iteration"] for row in rows] == [0, 1, 2]
    assert [row["samples"]["byte_offset"] for row in rows] == [0, 8, 16]
    np.testing.assert_array_equal(
        np.fromfile(binary_path, dtype=np.complex64),
        np.asarray([1j, 1 + 1j, 2 + 1j], dtype=np.complex64),
    )


def test_writer_appends_after_existing_binary_data(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "samples.jsonl"
    binary_path = tmp_path / "samples.cf32"
    jsonl_path.write_text('{"iteration":0}\n', encoding="utf-8")
    np.asarray([3 + 4j], dtype=np.complex64).tofile(binary_path)

    with AsyncDatasetWriter(
        jsonl_path,
        truncate=False,
        binary_paths={"samples": binary_path},
    ) as writer:
        writer.submit(
            {"iteration": 1, "samples": {"byte_offset": 0}},
            {"samples": np.asarray([5 + 6j], dtype=np.complex64)},
        )

    rows = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
    assert rows[-1]["samples"]["byte_offset"] == 8

