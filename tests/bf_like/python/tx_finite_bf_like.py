#!/usr/bin/env python3
"""Transmit a finite BF-like capture as one continuous UHD burst.

This mirrors ``tests/wifi/python/tx_finite_wifi_beacons.py``: every sounding
frame is placed at its nominal period inside a zero-filled buffer and the
whole buffer is sent without reopening the RF burst between frames.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import uhd

from src.python.bf_sensing.bf_like_phy import (
    BfData,
    GOLAY52_PROFILE_ID,
    GOLAY52_TRAINING_SEQUENCE_ID,
    build_bf_like_waveform,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", default="CHANGE_ME_USRP_SERIAL")
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--antenna", default="TX/RX")
    parser.add_argument("--freq", type=float, default=2.462e9)
    parser.add_argument("--rate", type=float, default=20e6)
    parser.add_argument("--bandwidth", type=float, default=20e6)
    parser.add_argument("--gain", type=float, default=76.0)
    parser.add_argument("--amplitude", type=float, default=0.68)
    parser.add_argument("--period-ms", type=float, default=100.0)
    parser.add_argument("--num-packets", type=int, default=60)
    parser.add_argument("--experiment-id", type=int, required=True)
    parser.add_argument("--session-id", type=int, default=1)
    parser.add_argument("--transmitter-id", type=int, default=1)
    parser.add_argument("--receiver-group-id", type=int, default=0)
    parser.add_argument("--profile-id", type=int, choices=[1, 2], default=1)
    parser.add_argument(
        "--training-sequence-id",
        type=lambda value: int(value, 0),
        default=1,
    )
    parser.add_argument("--training-seed", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_packets <= 0:
        raise SystemExit("--num-packets must be positive")
    if args.period_ms <= 0:
        raise SystemExit("--period-ms must be positive")
    if (
        args.profile_id == GOLAY52_PROFILE_ID
        and args.training_sequence_id != GOLAY52_TRAINING_SEQUENCE_ID
    ):
        raise SystemExit("Golay52 profile requires --training-sequence-id 0x5201")

    period_samples = int(round(args.period_ms * 1e-3 * args.rate))
    tx_buffer = np.zeros(period_samples * args.num_packets, dtype=np.complex64)

    for counter in range(args.num_packets):
        data = BfData(
            experiment_id=args.experiment_id,
            session_id=args.session_id,
            transmitter_id=args.transmitter_id,
            receiver_group_id=args.receiver_group_id,
            packet_counter=counter,
            sounding_index=counter,
            training_sequence_id=args.training_sequence_id,
            training_seed=args.training_seed,
            center_frequency_hz=int(round(args.freq)),
            sample_rate_hz=int(round(args.rate)),
            bandwidth_hz=int(round(args.bandwidth)),
            tx_gain_db_x100=int(round(args.gain * 100.0)),
            tx_channel=args.channel,
            frame_period_us=int(round(args.period_ms * 1000.0)),
        )
        waveform, _, _ = build_bf_like_waveform(
            data,
            profile_id=args.profile_id,
            training_sequence_id=args.training_sequence_id,
        )
        waveform = np.asarray(waveform, dtype=np.complex64).reshape(-1)
        if waveform.size > period_samples:
            raise RuntimeError(
                f"waveform ({waveform.size}) exceeds period ({period_samples})"
            )
        peak = float(np.max(np.abs(waveform)))
        if peak <= 0:
            raise RuntimeError("waveform has zero amplitude")
        waveform *= np.float32(args.amplitude / peak)
        start = counter * period_samples
        tx_buffer[start : start + waveform.size] = waveform

    print(f"BF-like packets  : {args.num_packets}")
    print(f"Period samples   : {period_samples}")
    print(f"Total samples    : {tx_buffer.size}")
    print(f"Buffer duration  : {tx_buffer.size / args.rate:.3f} s")
    print(f"Experiment ID    : {args.experiment_id}")
    if args.dry_run:
        print("Dry run completed; no RF transmitted.")
        return

    usrp = uhd.usrp.MultiUSRP(f"serial={args.serial}")
    usrp.set_tx_rate(args.rate, args.channel)
    usrp.set_tx_freq(uhd.types.TuneRequest(args.freq), args.channel)
    usrp.set_tx_gain(args.gain, args.channel)
    usrp.set_tx_bandwidth(args.bandwidth, args.channel)
    usrp.set_tx_antenna(args.antenna, args.channel)

    stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
    stream_args.channels = [args.channel]
    streamer = usrp.get_tx_stream(stream_args)

    metadata = uhd.types.TXMetadata()
    metadata.has_time_spec = False
    metadata.start_of_burst = True
    metadata.end_of_burst = False

    offset = 0
    zero_sends = 0
    while offset < tx_buffer.size:
        sent = streamer.send(tx_buffer[offset:], metadata)
        metadata.start_of_burst = False
        if sent == 0:
            zero_sends += 1
            time.sleep(0.001)
            continue
        offset += sent

    end_metadata = uhd.types.TXMetadata()
    end_metadata.has_time_spec = False
    end_metadata.start_of_burst = False
    end_metadata.end_of_burst = True
    streamer.send(np.zeros((1, 0), dtype=np.complex64), end_metadata)

    print(f"Sent samples      : {offset}")
    print(f"Zero sends        : {zero_sends}")


if __name__ == "__main__":
    main()
