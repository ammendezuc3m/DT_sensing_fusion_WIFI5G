#!/usr/bin/env python3
"""Measure raw B210 receive power without depending on WiFi decoding."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import uhd


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", default="CHANGE_ME_USRP_SERIAL")
    parser.add_argument("--freq", type=float, default=2.462e9)
    parser.add_argument("--rate", type=float, default=20e6)
    parser.add_argument("--gain", type=float, default=45.0)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--antenna", default="RX2")
    parser.add_argument("--duration-s", type=float, default=15.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.duration_s <= 0:
        parser.error("--duration-s must be positive")
    return args


def dbfs(power: float) -> float:
    return 10.0 * math.log10(max(power, 1e-20))


def main() -> int:
    args = arguments()
    usrp = uhd.usrp.MultiUSRP(f"serial={args.serial}")
    usrp.set_rx_rate(args.rate, args.channel)
    usrp.set_rx_freq(uhd.types.TuneRequest(args.freq), args.channel)
    usrp.set_rx_gain(args.gain, args.channel)
    usrp.set_rx_bandwidth(args.rate, args.channel)
    usrp.set_rx_antenna(args.antenna, args.channel)

    stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
    stream_args.channels = [args.channel]
    streamer = usrp.get_rx_stream(stream_args)
    buffer = np.zeros(
        (1, max(streamer.get_max_num_samps(), 200000)),
        dtype=np.complex64,
    )
    metadata = uhd.types.RXMetadata()
    command = uhd.types.StreamCMD(
        uhd.types.StreamMode.start_cont
    )
    command.stream_now = True
    streamer.issue_stream_cmd(command)

    started_unix_ns = time.time_ns()
    deadline = time.monotonic() + args.duration_s
    windows: list[dict] = []
    errors: dict[str, int] = {}
    total_samples = 0
    try:
        while time.monotonic() < deadline:
            received = streamer.recv(buffer, metadata, 1.0)
            error_name = str(metadata.error_code)
            if error_name != "RXMetadataErrorCode.none":
                errors[error_name] = errors.get(error_name, 0) + 1
            if received <= 0:
                continue
            samples = buffer[0, :received]
            mean_power = float(np.mean(np.abs(samples) ** 2))
            peak_power = float(np.max(np.abs(samples) ** 2))
            total_samples += received
            windows.append(
                {
                    "unix_ns": time.time_ns(),
                    "samples": received,
                    "mean_power_dbfs": dbfs(mean_power),
                    "peak_power_dbfs": dbfs(peak_power),
                }
            )
    finally:
        stop = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
        streamer.issue_stream_cmd(stop)

    mean_values = np.asarray(
        [row["mean_power_dbfs"] for row in windows],
        dtype=np.float64,
    )
    peak_values = np.asarray(
        [row["peak_power_dbfs"] for row in windows],
        dtype=np.float64,
    )
    summary = {
        "schema": "raw_rx_power_v1",
        "started_unix_ns": started_unix_ns,
        "finished_unix_ns": time.time_ns(),
        "serial": args.serial,
        "freq_hz": args.freq,
        "sample_rate_hz": args.rate,
        "gain_db": args.gain,
        "channel": args.channel,
        "antenna": args.antenna,
        "total_samples": total_samples,
        "windows": len(windows),
        "metadata_errors": errors,
        "mean_power_dbfs": {
            "min": float(np.min(mean_values)),
            "median": float(np.median(mean_values)),
            "p95": float(np.percentile(mean_values, 95)),
            "max": float(np.max(mean_values)),
        },
        "peak_power_dbfs": {
            "median": float(np.median(peak_values)),
            "p95": float(np.percentile(peak_values, 95)),
            "max": float(np.max(peak_values)),
        },
        "measurements": windows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({key: value for key, value in summary.items()
                      if key != "measurements"}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
