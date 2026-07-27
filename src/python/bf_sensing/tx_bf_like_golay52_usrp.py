#!/usr/bin/env python3
"""TX entry point for the Golay-52 subcarrier BF-like profile."""

from __future__ import annotations

import sys
from pathlib import Path

PYTHON_ROOT = Path(__file__).resolve().parents[1]
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from wifi_sensing.tx_wifi_usrp import main


def _insert_default(option: str, value: str) -> None:
    if option not in sys.argv:
        sys.argv[1:1] = [option, value]


if __name__ == "__main__":
    if "--mode" not in sys.argv and "--beacon" not in sys.argv and "--bf" not in sys.argv:
        sys.argv[1:1] = ["--mode", "bf"]
    _insert_default("--bf-profile-id", "2")
    _insert_default("--training-sequence-id", "0x5201")
    main()
