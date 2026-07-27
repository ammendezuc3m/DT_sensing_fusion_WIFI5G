#!/usr/bin/env python3
"""Bounded online 5G receiver producing H_SSB and common event timestamps."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
SSB_DIR = THIS_DIR.parent / "ssb_python"
if str(SSB_DIR) not in sys.path:
    sys.path.insert(0, str(SSB_DIR))

from cfo_utils import apply_frequency_correction  # noqa: E402
from profile_online_datassb_pipeline import (  # noqa: E402
    capture_one_block,
    configure_usrp,
    extract_rxgrid_from_waveform,
    make_rx_streamer,
)

from .nr_ssb_channel import estimate_ssb_channel
from .cfo_warmup import estimate_cfo_warmup


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--serial", required=True)
    parser.add_argument("--freq", type=float, default=3541.44e6)
    parser.add_argument("--rate", type=float, default=15.36e6)
    parser.add_argument("--gain", type=float, default=60.0)
    parser.add_argument("--duration-ms", type=float, default=20.0)
    parser.add_argument("--channel", type=int, default=0)
    parser.add_argument("--antenna", default="")
    parser.add_argument("--settle-sec", type=float, default=0.5)
    parser.add_argument("--nfft", type=int, default=512)
    parser.add_argument("--demod-rb", type=int, default=30)
    parser.add_argument("--nrb-ssb", type=int, default=20)
    parser.add_argument("--num-symbols", type=int, default=6)
    parser.add_argument("--force-nid2", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--force-ncellid", type=int)
    parser.add_argument("--force-ibar-ssb", type=int)
    parser.add_argument("--min-pss-metric", type=float, default=0.50)
    parser.add_argument("--min-sss-metric", type=float, default=0.10)
    parser.add_argument("--enable-cfo-correction", action="store_true")
    parser.add_argument("--manual-cfo-hz", type=float)
    parser.add_argument("--cfo-warmup-iters", type=int, default=30)
    parser.add_argument("--cfo-correction-sign", type=float, default=-1.0)
    parser.add_argument("--max-cfo-abs-hz", type=float, default=30000.0)
    parser.add_argument("--warmup-iters", type=int, default=5)
    parser.add_argument("--duration-s", type=float, required=True)
    parser.add_argument("--progress-every", type=int, default=25)
    parser.add_argument("--processing-workers", type=int, default=2)
    parser.add_argument("--clock-anchor", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-rxgrid-cf32", type=Path, required=True)
    parser.add_argument("--output-hssb-cf32", type=Path, required=True)
    parser.add_argument("--truncate-output", action="store_true")
    args = parser.parse_args()
    if args.duration_s <= 0:
        parser.error("--duration-s must be positive")
    if args.processing_workers < 1:
        parser.error("--processing-workers must be positive")
    if args.force_ncellid is not None and not 0 <= args.force_ncellid <= 1007:
        parser.error("--force-ncellid must be in 0..1007")
    if args.force_ibar_ssb is not None and not 0 <= args.force_ibar_ssb <= 7:
        parser.error("--force-ibar-ssb must be in 0..7")
    return args


def complex_json(values: np.ndarray) -> list[dict[str, float]]:
    return [
        {"real": float(value.real), "imag": float(value.imag)}
        for value in np.asarray(values, dtype=np.complex64).reshape(-1, order="C")
    ]


def load_anchor(path: Path) -> dict:
    anchor = json.loads(path.read_text(encoding="utf-8"))
    if anchor.get("schema") != "rx_host_clock_anchor_v1":
        raise ValueError(f"Unsupported clock anchor: {anchor.get('schema')}")
    return anchor


def main() -> int:
    args = arguments()
    anchor = load_anchor(args.clock_anchor)
    for path in (
        args.output_jsonl,
        args.output_rxgrid_cf32,
        args.output_hssb_cf32,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if args.truncate_output else "ab"
    text_mode = "w" if args.truncate_output else "a"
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
    print(
        "READY | joint_5g_hssb "
        f"| rate={actual_rate:.3f} | freq={actual_frequency:.3f} "
        f"| cfo={cfo_hz:.3f}",
        flush=True,
    )
    deadline = time.monotonic() + args.duration_s
    iteration = 0
    valid_rows = 0
    invalid_rows = 0
    cached_ncellid = args.force_ncellid
    cached_ibar_ssb = args.force_ibar_ssb
    block_duration_ns = int(round(samples_per_block / actual_rate * 1e9))
    clock_offset = int(anchor["unix_minus_monotonic_ns"])
    with (
        args.output_jsonl.open(text_mode, encoding="utf-8", buffering=1) as jsonl,
        args.output_rxgrid_cf32.open(mode) as rxgrid_binary,
        args.output_hssb_cf32.open(mode) as hssb_binary,
    ):
        while time.monotonic() < deadline:
            loop_started = time.monotonic_ns()
            try:
                capture_call_started = time.monotonic_ns()
                waveform = capture_one_block(
                    rx_streamer=streamer,
                    total_samples=samples_per_block,
                    max_samps=max_samples,
                )
                capture_finished_monotonic_ns = time.monotonic_ns()
                capture_finished_unix_ns = time.time_ns()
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
                    force_ncellid=cached_ncellid,
                    force_ibar_ssb=cached_ibar_ssb,
                )
                if estimate.sss_metric < args.min_sss_metric:
                    raise ValueError(
                        f"SSS metric below threshold: {estimate.sss_metric:.4f}"
                    )
                # Cell identity and target SSB are stable in this installation.
                # Detecting them once avoids an exhaustive 336-sequence SSS
                # search for every subsequent 20 ms block.
                cached_ncellid = estimate.ncellid
                cached_ibar_ssb = estimate.ibar_ssb
                if valid_rows == 0:
                    print(
                        "SSB_LOCK "
                        f"| ncellid={estimate.ncellid} "
                        f"| nid1={estimate.nid1} "
                        f"| nid2={estimate.nid2} "
                        f"| ibar_ssb={estimate.ibar_ssb} "
                        f"| sss_metric={estimate.sss_metric:.4f} "
                        f"| dmrs_metric_db={estimate.dmrs_metric_db:.3f}",
                        flush=True,
                    )
                timing_offset = int(timing["timing_offset_samples"])
                event_monotonic_ns = (
                    capture_finished_monotonic_ns
                    - block_duration_ns
                    + int(round(timing_offset / actual_rate * 1e9))
                )
                event_unix_ns = event_monotonic_ns + clock_offset
                rxgrid_offset = rxgrid_binary.tell()
                hssb_offset = hssb_binary.tell()
                np.asarray(grid, dtype=np.complex64).reshape(
                    -1,
                    order="C",
                ).tofile(rxgrid_binary)
                estimate.channel.reshape(-1, order="C").tofile(hssb_binary)
                row = {
                    "schema": "joint_5g_hssb_jsonl_v1",
                    "protocol_version": 1,
                    "waveform_type": "5g_ssb",
                    "profile_id": "n78_ssb_30khz",
                    "iteration": iteration,
                    "valid": True,
                    "error": "",
                    "event_monotonic_ns": event_monotonic_ns,
                    "event_unix_ns": event_unix_ns,
                    "timestamp_unix": event_unix_ns / 1e9,
                    "timestamp_utc": datetime.fromtimestamp(
                        event_unix_ns / 1e9,
                        tz=timezone.utc,
                    ).isoformat(),
                    "timestamp_semantics": (
                        "estimated_rf_pss_event_from_block_end_host_delivery_"
                        "and_sample_offset; RX_host_CLOCK_MONOTONIC converted_"
                        "to_CLOCK_REALTIME_with_host_specific_anchor; cross_"
                        "host_accuracy_depends_on_NTP; includes_USB_host_"
                        "delivery_uncertainty"
                    ),
                    "clock_anchor_host": anchor.get("host"),
                    "clock_anchor_schema": anchor["schema"],
                    "clock_anchor_uncertainty_ns": anchor[
                        "sampling_uncertainty_ns"
                    ],
                    "capture_call_started_monotonic_ns": capture_call_started,
                    "capture_finished_monotonic_ns": capture_finished_monotonic_ns,
                    "capture_finished_unix_ns": capture_finished_unix_ns,
                    "center_frequency_hz": actual_frequency,
                    "sample_rate_hz": actual_rate,
                    "cfo_hz": cfo_hz,
                    "usrp": {
                        "serial": args.serial,
                        "channel": args.channel,
                        "gain_db": actual_gain,
                    },
                    "feature_name": "hSSB",
                    "feature_dtype": "complex64",
                    "feature_shape": [240, 4],
                    "feature_flatten_order": "C",
                    "feature_count": 960,
                    "complex_features": complex_json(estimate.channel),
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
                        "pss_metric": pss_metric,
                        "sss_metric": estimate.sss_metric,
                        "pbch_dmrs_metric_db": estimate.dmrs_metric_db,
                        "known_reference_re": estimate.reference_count,
                        "channel_residual_power": estimate.residual_power,
                        "timing_offset_samples": timing_offset,
                        "timing_offset_ms": 1e3 * timing_offset / actual_rate,
                        "capture_time_ms": (
                            capture_finished_monotonic_ns
                            - capture_call_started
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
                        "loop_time_ms": (
                            time.monotonic_ns() - loop_started
                        )
                        / 1e6,
                    },
                }
                jsonl.write(
                    json.dumps(row, separators=(",", ":"), allow_nan=False)
                    + "\n"
                )
                jsonl.flush()
                rxgrid_binary.flush()
                hssb_binary.flush()
                valid_rows += 1
            except Exception as error:
                invalid_rows += 1
                print(
                    f"INVALID | iteration={iteration} | {error}",
                    file=sys.stderr,
                    flush=True,
                )
            if (
                args.progress_every > 0
                and iteration % args.progress_every == 0
            ):
                print(
                    f"PROGRESS | iteration={iteration} | valid={valid_rows} "
                    f"| invalid={invalid_rows}",
                    flush=True,
                )
            iteration += 1
    print(
        f"SUMMARY | iterations={iteration} | valid={valid_rows} "
        f"| invalid={invalid_rows}",
        flush=True,
    )
    return 0 if valid_rows > 0 else 3


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
