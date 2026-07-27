#!/usr/bin/env python3
"""Build a reproducible pair manifest for testbed1 R5:R8 x C3:C6."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


POSITIONS = tuple(f"R{row}C{column}" for row in range(5, 9) for column in range(3, 7))
FIELDS = (
    "label",
    "split_group",
    "session_id",
    "day_id",
    "person_id",
    "wifi_jsonl",
    "wifi_line",
    "fiveg_jsonl",
    "fiveg_line",
    "delta_t_ms",
    "packet_counter",
    "run_id",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def acceptable(manifest: dict[str, Any]) -> bool:
    labels = manifest.get("labels", {})
    quality = manifest.get("wifi_reception_quality", {})
    tx = manifest.get("wifi_tx_integrity", {})
    timing = manifest.get("postprocess", {}).get(
        "wifi_timestamp_normalization", {}
    )
    return (
        labels.get("condition") == "occupied_static"
        and manifest.get("wifi_tx_strategy") == "timed"
        and quality.get("reception_ratio", 0.0) >= 0.80
        and quality.get("maximum_consecutive_loss", 10**9) <= 5
        and not tx.get("fatal_async_events", {"missing": 1})
        and tx.get("zero_sends") == 0
        and timing.get("features_without_timing") == 0
        and timing.get("unused_timing_rows") == 0
        and all(code == 0 for code in manifest.get("exit_codes", {}).values())
    )


def select_runs(dataset_root: Path) -> dict[str, tuple[Path, dict[str, Any]]]:
    selected: dict[str, tuple[Path, dict[str, Any]]] = {}
    for directory in dataset_root.iterdir():
        manifest_path = directory / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            manifest = load_json(manifest_path)
        except (OSError, ValueError):
            continue
        position = manifest.get("labels", {}).get("position")
        if position not in POSITIONS or not acceptable(manifest):
            continue
        previous = selected.get(position)
        if previous is None or directory.stat().st_mtime > previous[0].stat().st_mtime:
            selected[position] = (directory, manifest)
    missing = sorted(set(POSITIONS) - selected.keys())
    if missing:
        raise RuntimeError(f"Missing acceptable captures: {missing}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-index", type=Path, required=True)
    args = parser.parse_args()

    selected = select_runs(args.dataset_root)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    index: dict[str, Any] = {
        "schema": "testbed1_4x4_training_index_v1",
        "positions": list(POSITIONS),
        "dataset_root": str(args.dataset_root.resolve()),
        "runs": {},
        "total_pairs": 0,
    }

    with args.output_csv.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=FIELDS)
        writer.writeheader()
        for position in POSITIONS:
            run_dir, manifest = selected[position]
            pair_path = run_dir / "fusion" / "pairs.jsonl"
            pair_count = 0
            with pair_path.open(encoding="utf-8") as source:
                for line in source:
                    if not line.strip():
                        continue
                    pair = json.loads(line)
                    if not pair.get("valid_pair", False):
                        continue
                    writer.writerow(
                        {
                            "label": position,
                            "split_group": manifest["run_id"],
                            "session_id": manifest["run_id"],
                            "day_id": manifest["created_utc"][:10],
                            "person_id": manifest["labels"]["subject_id"],
                            "wifi_jsonl": pair["wifi"]["path"],
                            "wifi_line": int(pair["wifi"]["row_index"]) + 1,
                            "fiveg_jsonl": pair["ssb"]["path"],
                            "fiveg_line": int(pair["ssb"]["row_index"]) + 1,
                            "delta_t_ms": pair["delta_t_ms"],
                            "packet_counter": pair["wifi"]["packet_counter"],
                            "run_id": manifest["run_id"],
                        }
                    )
                    pair_count += 1
            index["runs"][position] = {
                "run_id": manifest["run_id"],
                "run_dir": str(run_dir.resolve()),
                "pairs": pair_count,
                "wifi_rows": manifest["counts"]["wifi_rows"],
                "ssb_rows": manifest["counts"]["ssb_rows"],
                "reception_ratio": manifest["wifi_reception_quality"][
                    "reception_ratio"
                ],
            }
            index["total_pairs"] += pair_count

    args.output_index.write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Manifest: {args.output_csv} ({index['total_pairs']} pairs)")
    print(f"Index: {args.output_index}")


if __name__ == "__main__":
    main()
