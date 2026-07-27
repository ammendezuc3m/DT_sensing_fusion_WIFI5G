#!/usr/bin/env python3
"""Run the online receiver for a bounded interval and stop it cleanly."""

from __future__ import annotations

import argparse
import signal
import subprocess


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--duration-s", type=float, required=True)
    args = parser.parse_args()
    if args.duration_s <= 0:
        parser.error("--duration-s must be positive")
    return args


def main() -> int:
    args = arguments()
    process = subprocess.Popen(
        ["stdbuf", "-oL", "-eL", args.binary, "--config", args.config],
        cwd=args.cwd,
    )
    try:
        return process.wait(timeout=args.duration_s)
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGINT)
        try:
            return process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
            return 124


if __name__ == "__main__":
    raise SystemExit(main())
