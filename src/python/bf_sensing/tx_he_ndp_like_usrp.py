#!/usr/bin/env python3
"""Convenience entry point for selectable 20/40 MHz ALB HE NDP-like transmission."""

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
    if "--bandwidth" not in sys.argv:
        sys.argv.extend(["--bandwidth", "40e6"])

    bandwidth = float(sys.argv[sys.argv.index("--bandwidth") + 1])
    if "--rate" not in sys.argv:
        sys.argv.extend(["--rate", str(bandwidth)])
    main()
