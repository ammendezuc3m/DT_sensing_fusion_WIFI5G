#!/usr/bin/env python3
"""Find periodic HE NDP-like candidates in a diagnostic receiver log."""

from __future__ import annotations

import argparse
import re
from pathlib import Path


PATTERN = re.compile(
    r"SYNC_CANDIDATE \| global_sample=(\d+).*?"
    r"rx_timestamp_ticks=(\d+|unavailable)"
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("--period-samples", type=int, default=4_000_000)
    parser.add_argument("--tolerance-samples", type=int, default=8_000)
    parser.add_argument("--minimum-chain", type=int, default=3)
    parser.add_argument("--maximum-missing-periods", type=int, default=4)
    args = parser.parse_args()

    matches = list(PATTERN.finditer(
        args.log.read_text(encoding="utf-8", errors="replace")
    ))
    use_device_ticks = bool(matches) and all(
        match.group(2) != "unavailable" for match in matches
    )
    sample_group = 2 if use_device_ticks else 1
    samples = sorted(int(match.group(sample_group)) for match in matches)
    chains: list[list[int]] = []
    consumed: set[int] = set()
    for start in samples:
        if start in consumed:
            continue
        chain = [start]
        current = start
        while True:
            choices: list[tuple[int, int, int]] = []
            for missing in range(args.maximum_missing_periods + 1):
                periods = missing + 1
                target = current + periods * args.period_samples
                for value in samples:
                    error = abs(value - target)
                    if value > current and error <= args.tolerance_samples:
                        choices.append((periods, error, value))
            if not choices:
                break
            _, _, current = min(choices)
            chain.append(current)
        if len(chain) >= args.minimum_chain:
            chains.append(chain)
            consumed.update(chain)

    print(f"synchronized_candidates={len(samples)}")
    print(f"timebase={'rx_timestamp_ticks' if use_device_ticks else 'global_sample'}")
    print(f"period_samples={args.period_samples}")
    print(f"tolerance_samples={args.tolerance_samples}")
    for index, chain in enumerate(chains, 1):
        deltas = [b - a for a, b in zip(chain, chain[1:])]
        print(
            f"chain={index} length={len(chain)} start={chain[0]} "
            f"samples={','.join(map(str, chain))} "
            f"deltas={','.join(map(str, deltas))}"
        )
    if not chains:
        print("no_periodic_chain_found")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
