#!/usr/bin/env python3
"""Bounded-memory continuous BF-like Golay52 transmitter for Doppler sensing."""

from __future__ import annotations

import argparse
import queue
import threading
import time
from dataclasses import dataclass

import numpy as np
import uhd

from .bf_like_phy import (
    BfData,
    GOLAY52_PROFILE_ID,
    GOLAY52_TRAINING_SEQUENCE_ID,
    build_bf_like_waveform,
)


@dataclass
class ProducerFailure:
    error: BaseException


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", default="CHANGE_ME_USRP_SERIAL")
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--antenna", default="TX/RX")
    parser.add_argument("--freq", type=float, default=2.462e9)
    parser.add_argument("--rate", type=float, default=20e6)
    parser.add_argument("--bandwidth", type=float, default=20e6)
    parser.add_argument("--gain", type=float, default=76.0)
    parser.add_argument("--amplitude", type=float, default=0.68)
    parser.add_argument("--period-ms", type=float, default=10.0)
    parser.add_argument("--duration-s", type=float, default=30.0)
    parser.add_argument("--num-packets", type=int)
    parser.add_argument("--chunk-packets", type=int, default=20)
    parser.add_argument("--queue-chunks", type=int, default=4)
    parser.add_argument("--experiment-id", type=int, required=True)
    parser.add_argument("--session-id", type=int, default=1)
    parser.add_argument("--transmitter-id", type=int, default=1)
    parser.add_argument("--receiver-group-id", type=int, default=0)
    parser.add_argument("--training-seed", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def validate(args: argparse.Namespace) -> int:
    if args.period_ms <= 0 or args.duration_s <= 0:
        raise SystemExit("--period-ms and --duration-s must be positive")
    if args.chunk_packets < 1 or args.queue_chunks < 1:
        raise SystemExit("--chunk-packets and --queue-chunks must be positive")
    packets = args.num_packets
    if packets is None:
        packets = int(round(args.duration_s * 1000.0 / args.period_ms))
    if packets < 1:
        raise SystemExit("number of packets must be positive")
    return packets


def build_period(args: argparse.Namespace, counter: int, period_samples: int) -> np.ndarray:
    data = BfData(
        experiment_id=args.experiment_id,
        session_id=args.session_id,
        transmitter_id=args.transmitter_id,
        receiver_group_id=args.receiver_group_id,
        packet_counter=counter,
        sounding_index=counter & 0xFFFF,
        training_sequence_id=GOLAY52_TRAINING_SEQUENCE_ID,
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
        profile_id=GOLAY52_PROFILE_ID,
        training_sequence_id=GOLAY52_TRAINING_SEQUENCE_ID,
    )
    waveform = np.asarray(waveform, dtype=np.complex64).reshape(-1)
    if waveform.size > period_samples:
        raise RuntimeError(
            f"waveform ({waveform.size}) exceeds period ({period_samples})"
        )
    peak = float(np.max(np.abs(waveform)))
    if peak <= 0:
        raise RuntimeError("waveform has zero amplitude")
    period = np.zeros(period_samples, dtype=np.complex64)
    period[: waveform.size] = waveform * np.float32(args.amplitude / peak)
    return period


def build_chunk(
    args: argparse.Namespace,
    first_counter: int,
    packet_count: int,
    period_samples: int,
) -> np.ndarray:
    chunk = np.empty(period_samples * packet_count, dtype=np.complex64)
    for relative in range(packet_count):
        start = relative * period_samples
        chunk[start : start + period_samples] = build_period(
            args, first_counter + relative, period_samples
        )
    return chunk


def producer(
    args: argparse.Namespace,
    packet_count: int,
    period_samples: int,
    output: queue.Queue,
) -> None:
    try:
        first = 0
        while first < packet_count:
            count = min(args.chunk_packets, packet_count - first)
            output.put(build_chunk(args, first, count, period_samples))
            first += count
    except BaseException as error:  # propagated to the streaming thread
        output.put(ProducerFailure(error))
    finally:
        output.put(None)


def dry_run(args: argparse.Namespace, packet_count: int, period_samples: int) -> int:
    started = time.monotonic()
    built = 0
    checksum = 0.0
    while built < packet_count:
        count = min(args.chunk_packets, packet_count - built)
        chunk = build_chunk(args, built, count, period_samples)
        checksum += float(np.sum(np.abs(chunk[: min(chunk.size, 4096)])))
        built += count
    elapsed = time.monotonic() - started
    on_air = packet_count * args.period_ms / 1000.0
    print(f"Built packets       : {built}")
    print(f"Build time s        : {elapsed:.6f}")
    print(f"On-air duration s   : {on_air:.6f}")
    print(f"Build/realtime ratio: {elapsed / on_air:.6f}")
    print(f"Sanity checksum     : {checksum:.6f}")
    return 0 if elapsed < on_air else 3


def main() -> int:
    args = arguments()
    packet_count = validate(args)
    period_samples = int(round(args.period_ms * 1e-3 * args.rate))
    if period_samples < 1:
        raise SystemExit("period rounds to zero samples")
    print(f"BF Doppler packets  : {packet_count}")
    print(f"Period ms           : {args.period_ms}")
    print(f"Period samples      : {period_samples}")
    print(f"Nominal duration s  : {packet_count * args.period_ms / 1000.0:.3f}")
    print(f"Chunk packets       : {args.chunk_packets}")
    print(
        "Maximum queued MiB  : "
        f"{period_samples * args.chunk_packets * args.queue_chunks * 8 / 2**20:.1f}"
    )
    if args.dry_run:
        return dry_run(args, packet_count, period_samples)

    usrp = uhd.usrp.MultiUSRP(f"serial={args.serial}")
    usrp.set_tx_rate(args.rate, args.channel)
    usrp.set_tx_freq(uhd.types.TuneRequest(args.freq), args.channel)
    usrp.set_tx_gain(args.gain, args.channel)
    usrp.set_tx_bandwidth(args.bandwidth, args.channel)
    usrp.set_tx_antenna(args.antenna, args.channel)
    stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
    stream_args.channels = [args.channel]
    streamer = usrp.get_tx_stream(stream_args)

    chunks: queue.Queue = queue.Queue(maxsize=args.queue_chunks)
    producer_thread = threading.Thread(
        target=producer,
        args=(args, packet_count, period_samples, chunks),
        name="bf-doppler-waveform-producer",
        daemon=True,
    )
    producer_thread.start()

    metadata = uhd.types.TXMetadata()
    metadata.has_time_spec = False
    metadata.start_of_burst = True
    metadata.end_of_burst = False
    sent_samples = 0
    zero_sends = 0
    producer_wait_s = 0.0
    started = time.monotonic()
    while True:
        wait_started = time.monotonic()
        item = chunks.get()
        producer_wait_s += time.monotonic() - wait_started
        if item is None:
            break
        if isinstance(item, ProducerFailure):
            raise item.error
        offset = 0
        while offset < item.size:
            sent = streamer.send(item[offset:], metadata)
            metadata.start_of_burst = False
            if sent == 0:
                zero_sends += 1
                time.sleep(0.0001)
                continue
            offset += sent
            sent_samples += sent

    producer_thread.join(timeout=5.0)
    end_metadata = uhd.types.TXMetadata()
    end_metadata.has_time_spec = False
    end_metadata.start_of_burst = False
    end_metadata.end_of_burst = True
    streamer.send(np.zeros((1, 0), dtype=np.complex64), end_metadata)
    elapsed = time.monotonic() - started
    print(f"Sent samples        : {sent_samples}")
    print(f"Expected samples    : {packet_count * period_samples}")
    print(f"TX runtime s        : {elapsed:.6f}")
    print(f"Producer wait s     : {producer_wait_s:.6f}")
    print(f"Zero sends          : {zero_sends}")
    return 0 if sent_samples == packet_count * period_samples else 4


if __name__ == "__main__":
    raise SystemExit(main())
