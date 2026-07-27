#!/usr/bin/env python3
"""Transmit a short diagnostic tone through one N310 RF channel."""

from __future__ import annotations

import argparse
import time

import numpy as np
import uhd


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--addr", default="N310_DATA_ADDR")
    parser.add_argument("--master-clock-rate", type=float, default=122.88e6)
    parser.add_argument("--freq", type=float, default=2.462e9)
    parser.add_argument("--rate", type=float, default=20.48e6)
    parser.add_argument("--tone-hz", type=float, default=1e6)
    parser.add_argument("--gain", type=float, default=65.0)
    parser.add_argument("--amplitude", type=float, default=0.25)
    parser.add_argument("--channel", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument("--duration-s", type=float, default=8.0)
    args = parser.parse_args()

    device_args = (
        f"type=n3xx,addr={args.addr},"
        f"master_clock_rate={args.master_clock_rate}"
    )
    usrp = uhd.usrp.MultiUSRP(device_args)
    usrp.set_tx_rate(args.rate, args.channel)
    usrp.set_tx_freq(uhd.types.TuneRequest(args.freq), args.channel)
    usrp.set_tx_gain(args.gain, args.channel)
    usrp.set_tx_antenna("TX/RX", args.channel)

    stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
    stream_args.channels = [args.channel]
    streamer = usrp.get_tx_stream(stream_args)
    sample_count = max(streamer.get_max_num_samps(), 65536)
    phase = 2.0 * np.pi * args.tone_hz * np.arange(sample_count) / args.rate
    waveform = (
        args.amplitude * np.exp(1j * phase)
    ).astype(np.complex64).reshape(1, -1)

    metadata = uhd.types.TXMetadata()
    metadata.has_time_spec = False
    metadata.start_of_burst = True
    metadata.end_of_burst = False
    deadline = time.monotonic() + args.duration_s
    sent = 0
    while time.monotonic() < deadline:
        sent += streamer.send(waveform, metadata)
        metadata.start_of_burst = False
    metadata.end_of_burst = True
    streamer.send(np.zeros((1, 0), dtype=np.complex64), metadata)
    print(
        f"channel={args.channel} sent_samples={sent} "
        f"actual_rate={usrp.get_tx_rate(args.channel)} "
        f"actual_freq={usrp.get_tx_freq(args.channel)} "
        f"actual_gain={usrp.get_tx_gain(args.channel)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
