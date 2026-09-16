#!/usr/bin/env python3
"""Convenience entry point for ALB HE NDP-like 40 MHz transmission."""

from __future__ import annotations

from pathlib import Path
import sys

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from wifi_sensing.tx_wifi_usrp import main


if __name__ == "__main__":
    if "--mode" not in sys.argv and "--he-ndp-like" not in sys.argv:
        sys.argv[1:1] = ["--mode", "he_ndp_like"]
    if "--rate" not in sys.argv:
        sys.argv.extend(["--rate", "40e6"])
    if "--bandwidth" not in sys.argv:
        sys.argv.extend(["--bandwidth", "40e6"])
    main()
