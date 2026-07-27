#!/usr/bin/env python3
"""Half-duplex two-USRP round-trip CSI capture.

The initiator sends one coded BF-like request and estimates the response.  The
responder estimates the request and returns the same round code after a fixed
device-time delay.  Forward and reverse estimates are deliberately written to
separate JSONL files; pairing and RTCSI multiplication happen off-line.

This is a new experiment path.  It does not import or modify the production
beacon receiver/transmitter or the existing one-way BF Doppler programs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from .rtcsi_phy import (
    FRAME_SAMPLES,
    ROUND_CODE_MODULUS,
    build_rtcsi_waveform,
    estimate_frame,
    estimate_to_json,
)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("initiator", "responder"))
    parser.add_argument("--serial", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--antenna", default="TX/RX")
    parser.add_argument("--freq", type=float, default=2.462e9)
    parser.add_argument("--rate", type=float, default=20e6)
    parser.add_argument("--bandwidth", type=float, default=20e6)
    parser.add_argument("--tx-gain", type=float, default=65.0)
    parser.add_argument("--rx-gain", type=float, default=55.0)
    parser.add_argument("--amplitude", type=float, default=0.55)
    parser.add_argument("--num-rounds", type=int, default=1500)
    parser.add_argument("--round-period-ms", type=float, default=20.0)
    parser.add_argument("--response-delay-ms", type=float, default=8.0)
    parser.add_argument("--receive-timeout-ms", type=float, default=18.0)
    parser.add_argument("--search-samples", type=int, default=400000)
    parser.add_argument("--detector-metric", type=float, default=0.18)
    parser.add_argument("--experiment-id", type=int, required=True)
    parser.add_argument("--session-id", type=int, default=1)
    parser.add_argument("--transmitter-id", type=int)
    parser.add_argument("--receiver-group-id", type=int, default=0)
    parser.add_argument("--start-delay-s", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.num_rounds < 1 or args.num_rounds >= ROUND_CODE_MODULUS:
        parser.error(f"--num-rounds must be in [1,{ROUND_CODE_MODULUS - 1}]")
    if args.round_period_ms <= 0 or args.response_delay_ms <= 0:
        parser.error("period and response delay must be positive")
    if args.response_delay_ms + 1.0 >= args.round_period_ms:
        parser.error("response delay must leave at least 1 ms before the next round")
    if args.search_samples < FRAME_SAMPLES + 512:
        parser.error("--search-samples is too short for one frame")
    if args.transmitter_id is None:
        args.transmitter_id = 1 if args.role == "initiator" else 2
    return args


def waveform(args: argparse.Namespace, round_index: int) -> np.ndarray:
    return build_rtcsi_waveform(
        round_index=round_index,
        experiment_id=args.experiment_id,
        session_id=args.session_id,
        transmitter_id=args.transmitter_id,
        receiver_group_id=args.receiver_group_id,
        center_frequency_hz=args.freq,
        sample_rate_hz=args.rate,
        bandwidth_hz=args.bandwidth,
        tx_gain_db=args.tx_gain,
        amplitude=args.amplitude,
    )


def dry_run(args: argparse.Namespace) -> int:
    build_started = time.perf_counter()
    frames = [
        (counter, waveform(args, counter))
        for counter in (0, args.num_rounds // 2, args.num_rounds - 1)
    ]
    build_elapsed_ms = 1000.0 * (time.perf_counter() - build_started) / 3.0
    started = time.perf_counter()
    checks = []
    for counter, frame in frames:
        capture = np.zeros(frame.size + 1024, dtype=np.complex64)
        capture[512 : 512 + frame.size] = frame
        estimate = estimate_frame(
            capture, sample_rate_hz=args.rate, minimum_metric=args.detector_metric
        )
        checks.append(
            estimate is not None and estimate.round_index == counter
        )
    elapsed_ms = 1000.0 * (time.perf_counter() - started) / 3.0
    print(f"DRY-RUN role={args.role}")
    print(f"frame_samples={FRAME_SAMPLES}")
    print(f"mean_build_ms={build_elapsed_ms:.3f}")
    print(f"mean_estimate_ms={elapsed_ms:.3f}")
    print(f"round_period_ms={args.round_period_ms:.3f}")
    print(f"response_delay_ms={args.response_delay_ms:.3f}")
    print(f"round_code_checks={checks}")
    if not all(checks):
        return 3
    if args.role == "responder" and elapsed_ms >= args.response_delay_ms:
        print("ERROR: processing is slower than the requested fixed response delay")
        return 4
    return 0


def configure_usrp(args: argparse.Namespace):
    try:
        import uhd
    except ImportError as error:
        raise SystemExit("UHD Python bindings are required for an RF run") from error

    usrp = uhd.usrp.MultiUSRP(f"serial={args.serial}")
    usrp.set_tx_rate(args.rate, args.channel)
    usrp.set_rx_rate(args.rate, args.channel)
    usrp.set_tx_freq(uhd.types.TuneRequest(args.freq), args.channel)
    usrp.set_rx_freq(uhd.types.TuneRequest(args.freq), args.channel)
    usrp.set_tx_gain(args.tx_gain, args.channel)
    usrp.set_rx_gain(args.rx_gain, args.channel)
    usrp.set_tx_bandwidth(args.bandwidth, args.channel)
    usrp.set_rx_bandwidth(args.bandwidth, args.channel)
    usrp.set_tx_antenna(args.antenna, args.channel)
    usrp.set_rx_antenna(args.antenna, args.channel)
    stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
    stream_args.channels = [args.channel]
    return (
        uhd,
        usrp,
        usrp.get_tx_stream(stream_args),
        usrp.get_rx_stream(stream_args),
    )


def timed_send(uhd, streamer, samples: np.ndarray, device_time_s: float) -> int:
    metadata = uhd.types.TXMetadata()
    metadata.has_time_spec = True
    metadata.time_spec = uhd.types.TimeSpec(device_time_s)
    metadata.start_of_burst = True
    metadata.end_of_burst = False
    sent_total = 0
    while sent_total < samples.size:
        sent = int(streamer.send(samples[sent_total:], metadata, 1.0))
        if sent <= 0:
            break
        sent_total += sent
        metadata.has_time_spec = False
        metadata.start_of_burst = False
    end = uhd.types.TXMetadata()
    end.has_time_spec = False
    end.start_of_burst = False
    end.end_of_burst = True
    streamer.send(np.zeros((1, 0), dtype=np.complex64), end, 0.1)
    return sent_total


def immediate_send(uhd, streamer, samples: np.ndarray) -> int:
    metadata = uhd.types.TXMetadata()
    metadata.has_time_spec = False
    metadata.start_of_burst = True
    metadata.end_of_burst = False
    sent_total = 0
    while sent_total < samples.size:
        sent = int(streamer.send(samples[sent_total:], metadata, 1.0))
        if sent <= 0:
            break
        sent_total += sent
        metadata.start_of_burst = False
    end = uhd.types.TXMetadata()
    end.has_time_spec = False
    end.start_of_burst = False
    end.end_of_burst = True
    streamer.send(np.zeros((1, 0), dtype=np.complex64), end, 0.1)
    return sent_total


def receive_one(
    uhd,
    streamer,
    *,
    rate: float,
    timeout_s: float,
    search_samples: int,
    minimum_metric: float,
    start_device_time_s: float | None = None,
):
    command = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
    command.num_samps = int(search_samples)
    command.stream_now = start_device_time_s is None
    if start_device_time_s is not None:
        command.time_spec = uhd.types.TimeSpec(start_device_time_s)
    streamer.issue_stream_cmd(command)
    metadata = uhd.types.RXMetadata()
    block = np.empty((1, min(streamer.get_max_num_samps(), 4096)), np.complex64)
    capture = np.empty(0, dtype=np.complex64)
    first_device_time = None
    window_device_time = None
    received_total = 0
    deadline = time.monotonic() + timeout_s
    while received_total < search_samples and time.monotonic() < deadline:
        count = int(streamer.recv(block, metadata, min(0.05, timeout_s)))
        if count > 0:
            if first_device_time is None:
                first_device_time = metadata.time_spec.get_real_secs()
                window_device_time = first_device_time
            capture = np.concatenate((capture, block[0, :count]))
            maximum_window = 3 * FRAME_SAMPLES
            if capture.size > maximum_window:
                removed = capture.size - maximum_window
                capture = capture[removed:]
                assert window_device_time is not None
                window_device_time += removed / rate
            received_total += count
            if capture.size >= FRAME_SAMPLES + 256:
                estimate = estimate_frame(
                    capture, sample_rate_hz=rate, minimum_metric=minimum_metric
                )
                if estimate is not None and window_device_time is not None:
                    stop = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
                    streamer.issue_stream_cmd(stop)
                    frame_device_time = (
                        window_device_time + estimate.frame_start / rate
                    )
                    return estimate, frame_device_time, received_total
        error_name = str(metadata.error_code)
        if "overflow" in error_name.lower():
            continue
        if "timeout" in error_name.lower() and count == 0:
            continue
    if capture.size == 0:
        return None, None, received_total
    estimate = estimate_frame(
        capture, sample_rate_hz=rate, minimum_metric=minimum_metric
    )
    if estimate is None or window_device_time is None:
        return None, None, received_total
    frame_device_time = window_device_time + estimate.frame_start / rate
    return estimate, frame_device_time, received_total


def append_row(output, row: dict) -> None:
    output.write(json.dumps(row, separators=(",", ":"), sort_keys=True) + "\n")
    output.flush()


def initiator(args: argparse.Namespace, uhd, usrp, tx, rx) -> int:
    frames = [waveform(args, counter) for counter in range(args.num_rounds)]
    period_s = args.round_period_ms / 1000.0
    received = mismatched = late = 0
    seen_rounds: set[int] = set()
    with args.output.open("w", encoding="utf-8") as output:
        print("READY initiator", flush=True)
        time.sleep(args.start_delay_s)
        for counter in range(args.num_rounds):
            round_started = time.monotonic()
            request_device_time = usrp.get_time_now().get_real_secs() + 0.003
            frame = frames[counter]
            if timed_send(uhd, tx, frame, request_device_time) != frame.size:
                print(f"WARN short-send round={counter}", file=sys.stderr)
            wait_s = request_device_time - usrp.get_time_now().get_real_secs() - 0.001
            if wait_s > 0:
                time.sleep(wait_s)
            estimate, frame_time, samples = receive_one(
                uhd,
                rx,
                rate=args.rate,
                timeout_s=args.receive_timeout_ms / 1000.0,
                search_samples=args.search_samples,
                minimum_metric=args.detector_metric,
                start_device_time_s=(
                    request_device_time + FRAME_SAMPLES / args.rate + 0.00025
                ),
            )
            if estimate is None:
                continue
            decoded_round_code = estimate.round_index
            assigned_round = counter
            if assigned_round in seen_rounds:
                continue
            seen_rounds.add(assigned_round)
            row = estimate_to_json(
                estimate,
                direction="ba",
                frame_device_time_s=frame_time,
                observed_unix_ns=time.time_ns(),
            )
            row.update(
                {
                    "decoded_round_code": decoded_round_code,
                    "round_index": assigned_round,
                    "expected_round_index": counter,
                    "request_device_time_s": request_device_time,
                    "received_samples": samples,
                }
            )
            append_row(output, row)
            received += 1
            elapsed = time.monotonic() - round_started
            if elapsed > period_s:
                late += 1
            else:
                time.sleep(period_s - elapsed)
    print(
        f"SUMMARY role=initiator expected={args.num_rounds} received={received} "
        f"mismatched={mismatched} late_rounds={late}",
        flush=True,
    )
    return 0


def responder(args: argparse.Namespace, uhd, usrp, tx, rx) -> int:
    frames = [waveform(args, counter) for counter in range(args.num_rounds)]
    response_delay_s = args.response_delay_ms / 1000.0
    received = responded = late = duplicates = 0
    last_round = -1
    first_frame_time = None
    # Extra attempts tolerate requests missed while the initiator starts.
    attempts = args.num_rounds + max(50, args.num_rounds // 10)
    with args.output.open("w", encoding="utf-8") as output:
        print("READY responder", flush=True)
        for _ in range(attempts):
            estimate, frame_time, samples = receive_one(
                uhd,
                rx,
                rate=args.rate,
                timeout_s=max(
                    args.receive_timeout_ms / 1000.0,
                    1.5 * args.round_period_ms / 1000.0,
                ),
                search_samples=args.search_samples,
                minimum_metric=args.detector_metric,
            )
            if estimate is None or frame_time is None:
                continue
            if first_frame_time is None:
                first_frame_time = frame_time
            assigned_round = int(
                round(
                    (frame_time - first_frame_time)
                    / (args.round_period_ms / 1000.0)
                )
            )
            if not 0 <= assigned_round < args.num_rounds:
                continue
            if assigned_round == last_round:
                duplicates += 1
                continue
            if assigned_round < last_round:
                continue
            last_round = assigned_round
            received += 1
            row = estimate_to_json(
                estimate,
                direction="ab",
                frame_device_time_s=frame_time,
                observed_unix_ns=time.time_ns(),
            )
            scheduled = frame_time + response_delay_s
            row.update(
                {
                    "decoded_round_code": estimate.round_index,
                    "round_index": assigned_round,
                    "scheduled_response_device_time_s": scheduled,
                    "received_samples": samples,
                }
            )
            append_row(output, row)
            if usrp.get_time_now().get_real_secs() + 0.0005 >= scheduled:
                late += 1
                row["response_status"] = "late_not_sent"
                continue
            response = frames[assigned_round]
            if timed_send(uhd, tx, response, scheduled) == response.size:
                responded += 1
            resume_rx_time = scheduled + response.size / args.rate + 0.00025
            wait_s = resume_rx_time - usrp.get_time_now().get_real_secs()
            if wait_s > 0:
                time.sleep(wait_s)
            if assigned_round >= args.num_rounds - 1:
                break
    print(
        f"SUMMARY role=responder received={received} responded={responded} "
        f"late={late} duplicates={duplicates}",
        flush=True,
    )
    return 0 if responded else 5


def main() -> int:
    args = arguments()
    if args.dry_run:
        return dry_run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    uhd, usrp, tx, rx = configure_usrp(args)
    if args.role == "initiator":
        return initiator(args, uhd, usrp, tx, rx)
    return responder(args, uhd, usrp, tx, rx)


if __name__ == "__main__":
    raise SystemExit(main())
