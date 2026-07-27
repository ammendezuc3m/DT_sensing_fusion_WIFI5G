"""Lightweight CFO warmup used by the joint 5G receiver.

This keeps the online JSONL path independent from the HDF5 dataset writer.
"""

from __future__ import annotations

import argparse

import numpy as np

from cfo_utils import estimate_cfo_cp_aligned
from extract_datassb_offline import detect_best_pss_timing
from profile_online_datassb_pipeline import capture_one_block


def estimate_cfo_warmup(
    rx_streamer,
    samples_per_block: int,
    max_samps: int,
    sample_rate: float,
    args: argparse.Namespace,
) -> tuple[float, list[dict]]:
    rows: list[dict] = []
    good_estimates: list[float] = []

    print("\n=== CFO warmup ===")
    print(f"iters:              {args.cfo_warmup_iters}")
    print(f"correction sign:    {args.cfo_correction_sign}")

    for iteration in range(args.cfo_warmup_iters):
        row = {
            "iter": iteration,
            "valid": 0,
            "nid2": -1,
            "timing_samples": -1,
            "pss_metric": np.nan,
            "cfo_median_hz": np.nan,
            "cfo_mean_hz": np.nan,
            "cfo_weighted_mean_hz": np.nan,
            "cfo_std_hz": np.nan,
            "error": "",
        }
        try:
            waveform = capture_one_block(
                rx_streamer=rx_streamer,
                total_samples=samples_per_block,
                max_samps=max_samps,
            )
            timing_info = detect_best_pss_timing(
                waveform=waveform,
                nfft=args.nfft,
                nrb_ssb=args.nrb_ssb,
                force_nid2=args.force_nid2,
            )
            timing = int(timing_info["timing_offset_samples"])
            metric = float(timing_info["metric"])
            cfo_info = estimate_cfo_cp_aligned(
                waveform_aligned=waveform[timing:],
                sample_rate=sample_rate,
                nfft=args.nfft,
                num_symbols=args.num_symbols,
            )
            cfo_median = cfo_info["median_hz"]
            valid = (
                metric >= args.min_pss_metric
                and cfo_info["ok"]
                and cfo_median is not None
                and abs(float(cfo_median)) <= args.max_cfo_abs_hz
            )
            if valid:
                good_estimates.append(float(cfo_median))
            row.update(
                {
                    "valid": int(valid),
                    "nid2": int(timing_info["nid2"]),
                    "timing_samples": timing,
                    "pss_metric": metric,
                    "cfo_median_hz": (
                        float(cfo_info["median_hz"])
                        if cfo_info["median_hz"] is not None
                        else np.nan
                    ),
                    "cfo_mean_hz": (
                        float(cfo_info["mean_hz"])
                        if cfo_info["mean_hz"] is not None
                        else np.nan
                    ),
                    "cfo_weighted_mean_hz": (
                        float(cfo_info["weighted_mean_hz"])
                        if cfo_info["weighted_mean_hz"] is not None
                        else np.nan
                    ),
                    "cfo_std_hz": (
                        float(cfo_info["std_hz"])
                        if cfo_info["std_hz"] is not None
                        else np.nan
                    ),
                }
            )
        except Exception as exc:
            row["error"] = str(exc)

        rows.append(row)
        print(
            f"[CFO {iteration + 1:03d}/{args.cfo_warmup_iters:03d}] "
            f"valid={row['valid']} "
            f"metric={row['pss_metric']:.3f} "
            f"cfo_median={row['cfo_median_hz']:.2f} Hz "
            f"cfo_wmean={row['cfo_weighted_mean_hz']:.2f} Hz "
            f"err={row['error']}",
            flush=True,
        )

    if not good_estimates:
        raise RuntimeError("No valid CFO warmup estimates.")

    cfo_final = float(np.median(np.asarray(good_estimates, dtype=np.float64)))
    print("\n=== CFO warmup result ===")
    print(f"valid estimates:    {len(good_estimates)}/{args.cfo_warmup_iters}")
    print(f"CFO median applied: {cfo_final:.3f} Hz")
    return cfo_final, rows
