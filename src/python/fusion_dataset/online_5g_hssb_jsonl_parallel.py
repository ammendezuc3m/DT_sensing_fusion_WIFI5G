#!/usr/bin/env python3
"""Parallel 5G SSB capture for the joint WiFi/5G dataset.

UHD acquisition remains single-threaded.  DSP runs in a bounded worker pool so
the receiver can acquire the next 20 ms block while earlier blocks are decoded.
The complete rxGrid and H_SSB are stored as complex64 binaries; JSONL contains
timestamps, quality metadata, shapes and byte offsets.
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
SSB_DIR = THIS_DIR.parent / "ssb_python"
if str(SSB_DIR) not in sys.path:
    sys.path.insert(0, str(SSB_DIR))

from cfo_utils import apply_frequency_correction  # noqa: E402
from profile_online_datassb_pipeline import (  # noqa: E402
    capture_one_block_with_metadata,
    configure_usrp,
    extract_rxgrid_from_waveform,
    make_rx_streamer,
)

from .cfo_warmup import estimate_cfo_warmup
from .nr_ssb_channel import estimate_ssb_channel
from .online_5g_hssb_jsonl import arguments, load_anchor
from .pipeline_warmup import run_pipeline_warmup


def analyze(
    waveform: np.ndarray,
    args: argparse.Namespace,
    cfo_hz: float,
    actual_rate: float,
    ncellid: int | None,
    ibar_ssb: int | None,
) -> dict:
    started = time.monotonic_ns()
    if args.enable_cfo_correction or args.manual_cfo_hz is not None:
        waveform = apply_frequency_correction(
            waveform=waveform,
            cfo_hz=cfo_hz,
            sample_rate=actual_rate,
            sign=args.cfo_correction_sign,
        )
    _, grid, timing, breakdown = extract_rxgrid_from_waveform(
        waveform=waveform,
        args=args,
    )
    pss_metric = float(timing.get("metric", 0.0))
    if (
        pss_metric < args.min_pss_metric
        or grid is None
        or grid.shape != (240, 4)
    ):
        raise ValueError(
            f"invalid PSS/grid: metric={pss_metric:.4f}, "
            f"shape={None if grid is None else grid.shape}"
        )
    estimate = estimate_ssb_channel(
        grid,
        nid2=int(timing["nid2"]),
        force_ncellid=ncellid,
        force_ibar_ssb=ibar_ssb,
    )
    if estimate.sss_metric < args.min_sss_metric:
        raise ValueError(
            f"SSS metric below threshold: {estimate.sss_metric:.4f}"
        )
    return {
        "grid": np.asarray(grid, dtype=np.complex64),
        "estimate": estimate,
        "timing": timing,
        "breakdown": breakdown,
        "pss_metric": pss_metric,
        "analysis_time_ms": (time.monotonic_ns() - started) / 1e6,
    }


def main() -> int:
    args = arguments()
    stop_requested = False

    def request_stop(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(
            "STOP_REQUESTED | finishing current capture and queued DSP",
            flush=True,
        )

    previous_sigint = signal.signal(signal.SIGINT, request_stop)
    processing_workers = args.processing_workers
    anchor = load_anchor(args.clock_anchor)
    for path in (
        args.output_jsonl,
        args.output_rxgrid_cf32,
        args.output_hssb_cf32,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    usrp = configure_usrp(args)
    actual_rate = float(usrp.get_rx_rate(args.channel))
    actual_frequency = float(usrp.get_rx_freq(args.channel))
    actual_gain = float(usrp.get_rx_gain(args.channel))
    samples_per_block = int(round(actual_rate * args.duration_ms * 1e-3))
    streamer = make_rx_streamer(usrp, args.channel)
    max_samples = streamer.get_max_num_samps()
    if args.manual_cfo_hz is not None:
        cfo_hz = float(args.manual_cfo_hz)
    elif args.enable_cfo_correction:
        cfo_hz, _ = estimate_cfo_warmup(
            rx_streamer=streamer,
            samples_per_block=samples_per_block,
            max_samps=max_samples,
            sample_rate=actual_rate,
            args=args,
        )
    else:
        cfo_hz = 0.0

    # Resolve the fixed cell/SSB identity before parallel decoding.
    ncellid = args.force_ncellid
    ibar_ssb = args.force_ibar_ssb
    lock_attempts = 0
    while (
        not stop_requested
        and (ncellid is None or ibar_ssb is None)
    ):
        lock_attempts += 1
        captured_block = capture_one_block_with_metadata(
            rx_streamer=streamer,
            total_samples=samples_per_block,
            max_samps=max_samples,
            sample_rate_hz=actual_rate,
        )
        try:
            locked = analyze(
                captured_block.waveform,
                args,
                cfo_hz,
                actual_rate,
                ncellid,
                ibar_ssb,
            )
            ncellid = locked["estimate"].ncellid
            ibar_ssb = locked["estimate"].ibar_ssb
        except ValueError:
            if lock_attempts >= 20:
                raise RuntimeError("Could not lock 5G cell in 20 attempts")
    if stop_requested:
        signal.signal(signal.SIGINT, previous_sigint)
        print(
            "SUMMARY | captured=0 | valid=0 | invalid=0 | capture_errors=0",
            flush=True,
        )
        return 130

    run_pipeline_warmup(
        iterations=args.warmup_iters,
        capture=lambda: capture_one_block_with_metadata(
            rx_streamer=streamer,
            total_samples=samples_per_block,
            max_samps=max_samples,
            sample_rate_hz=actual_rate,
        ),
        analyze=lambda captured_block: analyze(
            captured_block.waveform,
            args,
            cfo_hz,
            actual_rate,
            ncellid,
            ibar_ssb,
        ),
    )

    print(
        "READY | joint_5g_hssb_parallel "
        f"| rate={actual_rate:.3f} | freq={actual_frequency:.3f} "
        f"| cfo={cfo_hz:.3f} | ncellid={ncellid} "
        f"| ibar_ssb={ibar_ssb} | workers={processing_workers}",
        flush=True,
    )

    block_duration_ns = int(round(samples_per_block / actual_rate * 1e9))
    clock_offset = int(anchor["unix_minus_monotonic_ns"])
    deadline = time.monotonic() + args.duration_s
    pending: deque[tuple[int, dict, Future]] = deque()
    valid_rows = 0
    invalid_rows = 0
    capture_errors = 0
    captured = 0
    mode = "wb" if args.truncate_output else "ab"
    text_mode = "w" if args.truncate_output else "a"

    with (
        ThreadPoolExecutor(max_workers=processing_workers) as pool,
        args.output_jsonl.open(text_mode, encoding="utf-8", buffering=1) as jsonl,
        args.output_rxgrid_cf32.open(mode) as rxgrid_binary,
        args.output_hssb_cf32.open(mode) as hssb_binary,
    ):
        def consume_one() -> None:
            nonlocal valid_rows, invalid_rows
            iteration, capture, future = pending.popleft()
            try:
                result = future.result()
                grid = result["grid"]
                estimate = result["estimate"]
                timing = result["timing"]
                breakdown = result["breakdown"]
                timing_offset = int(timing["timing_offset_samples"])
                event_device_ticks = (
                    capture["block_start_device_ticks"]
                    + timing_offset
                )
                event_monotonic_ns = (
                    capture["finished_monotonic_ns"]
                    - block_duration_ns
                    + int(round(timing_offset / actual_rate * 1e9))
                )
                event_unix_ns = event_monotonic_ns + clock_offset
                rxgrid_offset = rxgrid_binary.tell()
                hssb_offset = hssb_binary.tell()
                grid.reshape(-1, order="C").tofile(rxgrid_binary)
                estimate.channel.reshape(-1, order="C").tofile(hssb_binary)
                row = {
                    "schema": "joint_5g_hssb_jsonl_v1",
                    "protocol_version": 1,
                    "waveform_type": "5g_ssb",
                    "profile_id": "n78_ssb_30khz",
                    "iteration": iteration,
                    "valid": True,
                    "error": "",
                    "clock_domain": "local_device_epoch",
                    "block_start_device_ticks": capture[
                        "block_start_device_ticks"
                    ],
                    "detector_offset_samples": timing_offset,
                    "event_device_ticks": event_device_ticks,
                    "device_tick_rate_hz": capture["tick_rate_hz"],
                    "reference_point": "ssb_pss_start",
                    "canonical_timestamp_semantics": (
                        "local_usrp_device_time_first_sample_plus_"
                        "detector_offset_samples"
                    ),
                    "event_monotonic_ns": event_monotonic_ns,
                    "event_unix_ns": event_unix_ns,
                    "timestamp_unix": event_unix_ns / 1e9,
                    "timestamp_utc": datetime.fromtimestamp(
                        event_unix_ns / 1e9,
                        tz=timezone.utc,
                    ).isoformat(),
                    "timestamp_semantics": (
                        "host_operational_estimate_only_from_block_end_and_"
                        "detector_offset; cross_host_use_requires_ntp_anchors_"
                        "and_is_not_acquisition_alignment"
                    ),
                    "clock_anchor_schema": anchor["schema"],
                    "clock_anchor_uncertainty_ns": anchor[
                        "sampling_uncertainty_ns"
                    ],
                    "capture_call_started_monotonic_ns": capture[
                        "started_monotonic_ns"
                    ],
                    "capture_finished_monotonic_ns": capture[
                        "finished_monotonic_ns"
                    ],
                    "capture_finished_unix_ns": capture["finished_unix_ns"],
                    "center_frequency_hz": actual_frequency,
                    "sample_rate_hz": actual_rate,
                    "cfo_hz": cfo_hz,
                    "usrp": {
                        "channel": args.channel,
                        "gain_db": actual_gain,
                    },
                    "feature_name": "hSSB",
                    "feature_dtype": "complex64",
                    "feature_shape": [240, 4],
                    "feature_flatten_order": "C",
                    "feature_count": 960,
                    "feature_storage": "hssb_binary",
                    "raw_rxgrid": {
                        "path": args.output_rxgrid_cf32.name,
                        "path_semantics": "relative_to_jsonl_directory",
                        "byte_offset": rxgrid_offset,
                        "dtype": "complex64",
                        "shape": [240, 4],
                        "flatten_order": "C",
                    },
                    "hssb_binary": {
                        "path": args.output_hssb_cf32.name,
                        "path_semantics": "relative_to_jsonl_directory",
                        "byte_offset": hssb_offset,
                        "dtype": "complex64",
                        "shape": [240, 4],
                        "flatten_order": "C",
                    },
                    "numeric_metadata": {
                        "nid1": estimate.nid1,
                        "nid2": estimate.nid2,
                        "ncellid": estimate.ncellid,
                        "ibar_ssb": estimate.ibar_ssb,
                        "pss_metric": result["pss_metric"],
                        "sss_metric": estimate.sss_metric,
                        "pbch_dmrs_metric_db": estimate.dmrs_metric_db,
                        "known_reference_re": estimate.reference_count,
                        "channel_residual_power": estimate.residual_power,
                        "timing_offset_samples": timing_offset,
                        "timing_offset_ms": (
                            1e3 * timing_offset / actual_rate
                        ),
                        "capture_time_ms": (
                            capture["finished_monotonic_ns"]
                            - capture["started_monotonic_ns"]
                        )
                        / 1e6,
                        "pss_time_ms": float(
                            breakdown.get("pss_time_ms", 0.0)
                        ),
                        "ofdm_time_ms": float(
                            breakdown.get("ofdm_time_ms", 0.0)
                        ),
                        "dsp_time_ms": float(
                            breakdown.get("total_dsp_time_ms", 0.0)
                        ),
                        "analysis_time_ms": result["analysis_time_ms"],
                    },
                }
                jsonl.write(
                    json.dumps(row, separators=(",", ":"), allow_nan=False)
                    + "\n"
                )
                valid_rows += 1
            except Exception as error:
                invalid_rows += 1
                print(
                    f"INVALID | iteration={iteration} | {error}",
                    file=sys.stderr,
                    flush=True,
                )
            if args.progress_every > 0 and iteration % args.progress_every == 0:
                print(
                    f"PROGRESS | captured={captured} | written={valid_rows} "
                    f"| invalid={invalid_rows} | queued={len(pending)}",
                    flush=True,
                )
            if (valid_rows + invalid_rows) % 25 == 0:
                jsonl.flush()
                rxgrid_binary.flush()
                hssb_binary.flush()

        while not stop_requested and time.monotonic() < deadline:
            capture_started = time.monotonic_ns()
            try:
                captured_block = capture_one_block_with_metadata(
                    rx_streamer=streamer,
                    total_samples=samples_per_block,
                    max_samps=max_samples,
                    sample_rate_hz=actual_rate,
                )
            except RuntimeError as error:
                capture_errors += 1
                print(
                    f"CAPTURE_INVALID | count={capture_errors} | {error}",
                    file=sys.stderr,
                    flush=True,
                )
                continue
            capture_finished = time.monotonic_ns()
            metadata = {
                "started_monotonic_ns": capture_started,
                "finished_monotonic_ns": capture_finished,
                "finished_unix_ns": time.time_ns(),
                "block_start_device_ticks": (
                    captured_block.block_start_device_ticks
                ),
                "tick_rate_hz": captured_block.tick_rate_hz,
            }
            future = pool.submit(
                analyze,
                captured_block.waveform,
                args,
                cfo_hz,
                actual_rate,
                ncellid,
                ibar_ssb,
            )
            pending.append((captured, metadata, future))
            captured += 1
            if len(pending) >= processing_workers * 4:
                consume_one()
        while pending:
            consume_one()

    print(
        f"SUMMARY | captured={captured} | valid={valid_rows} "
        f"| invalid={invalid_rows} | capture_errors={capture_errors}",
        flush=True,
    )
    signal.signal(signal.SIGINT, previous_sigint)
    return 0 if valid_rows > 0 else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
