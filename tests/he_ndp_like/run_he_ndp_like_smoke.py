#!/usr/bin/env python3
"""Bounded N310-to-B210 RF run for the 40 MHz HE NDP-like profile.

Run this script on Spark. It starts the receiver on pc2, waits until UHD is
streaming, transmits a bounded N310 sequence from pc3pc4, and validates the
JSONL/CF32 closure before returning. Timed bursts are the robust default for
the nominal 100 ms period; continuous streamed batches remain optional.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
STORAGE_ROOT = Path("/srv/sync-experiments")
REMOTE_STORAGE_ROOT = Path("/mnt/sync-experiments")
CSI_ELEMENTS = 8 * 242
BYTES_PER_COMPLEX64 = 8


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-packets", type=int, default=20)
    parser.add_argument("--period-ms", type=float, default=100.0)
    parser.add_argument("--detector-threshold", type=float, default=0.90)
    parser.add_argument("--rx-gain-db", type=float, default=60.0)
    parser.add_argument("--tx-gain-db", type=float, default=65.0)
    parser.add_argument("--amplitude", type=float, default=0.80)
    parser.add_argument("--experiment-id", type=int)
    parser.add_argument("--session-id", type=int, default=1)
    parser.add_argument("--minimum-reception-percent", type=float, default=80.0)
    parser.add_argument("--stream-batch-packets", type=int, default=20)
    parser.add_argument("--stream-prefetch-batches", type=int, default=1)
    parser.add_argument(
        "--tx-strategy",
        choices=("timed", "streamed"),
        default="timed",
        help="timed is recommended for the nominal 100 ms campaign period",
    )
    parser.add_argument("--rx-guard-seconds", type=float, default=20.0)
    parser.add_argument("--rx-host", default="pc2")
    parser.add_argument("--tx-host", default="pc3pc4")
    parser.add_argument(
        "--rx-repo", type=Path,
        default=os.environ.get("SYNC_HE_NDP_RX_REPO"),
    )
    parser.add_argument(
        "--tx-repo", type=Path,
        default=os.environ.get("SYNC_HE_NDP_TX_REPO"),
    )
    parser.add_argument(
        "--rx-device-args",
        default=os.environ.get("SYNC_HE_NDP_RX_DEVICE_ARGS"),
    )
    parser.add_argument(
        "--tx-device-args",
        default=os.environ.get("SYNC_HE_NDP_TX_DEVICE_ARGS"),
    )
    parser.add_argument(
        "--tx-pythonpath",
        default=os.environ.get("SYNC_HE_NDP_TX_PYTHONPATH"),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=STORAGE_ROOT / "he-ndp-like",
    )
    parser.add_argument("--label")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.num_packets < 1:
        parser.error("--num-packets must be positive")
    if args.stream_batch_packets < 1:
        parser.error("--stream-batch-packets must be positive")
    if args.stream_prefetch_batches < 1:
        parser.error("--stream-prefetch-batches must be positive")
    if args.rx_guard_seconds <= 0:
        parser.error("--rx-guard-seconds must be positive")
    if args.period_ms <= 0:
        parser.error("--period-ms must be positive")
    if not 0.0 <= args.detector_threshold <= 1.0:
        parser.error("--detector-threshold must be in [0,1]")
    if not 0.0 <= args.minimum_reception_percent <= 100.0:
        parser.error("--minimum-reception-percent must be in [0,100]")
    for name in (
        "rx_repo", "tx_repo", "rx_device_args", "tx_device_args",
        "tx_pythonpath",
    ):
        if not getattr(args, name):
            parser.error(
                f"--{name.replace('_', '-')} or its SYNC_HE_NDP_* environment "
                "variable is required"
            )
    return args


def wait_ready(process: subprocess.Popen[str], log_path: Path) -> None:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"receiver exited before readiness: {process.returncode}"
            )
        if log_path.exists() and "STATUS | rate=" in log_path.read_text(
            encoding="utf-8", errors="replace"
        ):
            return
        time.sleep(0.25)
    raise RuntimeError("receiver did not report readiness within 30 seconds")


def count_nonempty_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as source:
        return sum(bool(line.strip()) for line in source)


def main() -> int:
    args = arguments()
    stamp = utc_stamp()
    experiment_id = args.experiment_id or int(time.time()) & 0xFFFFFFFF
    label = args.label or f"he-ndp-like-smoke-{stamp}"
    if re.fullmatch(r"[A-Za-z0-9_.-]+", label) is None:
        raise SystemExit("--label may contain only letters, digits, dot, _ and -")
    output_root = args.output_root.resolve()
    try:
        output_root.relative_to(STORAGE_ROOT)
    except ValueError:
        parser_message = "--output-root must be below /srv/sync-experiments"
        raise SystemExit(parser_message)
    run_dir = output_root / label
    remote_run = REMOTE_STORAGE_ROOT / run_dir.relative_to(STORAGE_ROOT)
    rx_dir = run_dir / "rx"
    tx_dir = run_dir / "tx"
    config_path = run_dir / "effective-config.json"
    remote_tx_first = f"/tmp/{label}-first-packet.npz"
    remote_tx_state = f"/tmp/{label}-tx-state.json"

    config = json.loads(
        (REPO_ROOT / "configs/pipelines/he_ndp_like_40mhz_online.json")
        .read_text(encoding="utf-8")
    )
    config["input"]["device_args"] = args.rx_device_args
    config["input"]["gain_db"] = args.rx_gain_db
    config["waveform_config"]["detector"]["metric_threshold"] = (
        args.detector_threshold
    )
    config["waveform_config"]["filters"]["experiment_id"] = experiment_id
    config["waveform_config"]["include_alb_data"] = True
    config["output"].update(
        {
            "feature_path": str(remote_run / "rx/features.jsonl"),
            "csi_raw_path": str(remote_run / "rx/he_ltf_csi.cf32"),
            "csi_elements_per_frame": CSI_ELEMENTS,
            "frame_timing_path": str(remote_run / "rx/frame-timings.jsonl"),
            "block_timing_path": str(remote_run / "rx/block-timings.jsonl"),
        }
    )

    rx_duration_s = (
        args.rx_guard_seconds
        + args.num_packets * args.period_ms / 1000.0
    )
    receiver_command = [
        "ssh", args.rx_host, "/usr/bin/python3", "-u",
        str(args.rx_repo / "tests/bf_like/campaign/run_receiver_for_duration.py"),
        "--binary", str(args.rx_repo / "build/cpp/online_waveform_pipeline"),
        "--config", str(remote_run / "effective-config.json"),
        "--cwd", str(args.rx_repo),
        "--duration-s", str(rx_duration_s),
    ]
    transmitter_command = [
        "ssh", args.tx_host, "env",
        f"PYTHONPATH={args.tx_pythonpath}",
        "/usr/bin/python3", "-u",
        str(args.tx_repo / "src/python/bf_sensing/tx_he_ndp_like_usrp.py"),
        "--device-args",
        args.tx_device_args,
        "--freq", "2462e6",
        "--rate", "40e6",
        "--hardware-rate", "40.96e6",
        "--gain", str(args.tx_gain_db),
        "--channel", "0",
        "--antenna", "TX/RX",
        "--bandwidth", "40e6",
        "--skip-bandwidth-setting",
        "--transmitter-id", "1",
        "--receiver-group-id", "0",
        "--experiment-id", str(experiment_id),
        "--session-id", str(args.session_id),
        "--period-ms", str(args.period_ms),
        "--num-packets", str(args.num_packets),
        "--tx-strategy", args.tx_strategy,
        "--stream-batch-packets", str(args.stream_batch_packets),
        "--stream-prefetch-batches", str(args.stream_prefetch_batches),
        "--amplitude", str(args.amplitude),
        "--progress-every", "5",
        "--save-first-npz", remote_tx_first,
        "--local-json", remote_tx_state,
    ]

    plan = {
        "schema": "alb_he_ndp_like_rf_smoke_v1",
        "label": label,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_id": experiment_id,
        "session_id": args.session_id,
        "num_packets": args.num_packets,
        "period_ms": args.period_ms,
        "detector_threshold": args.detector_threshold,
        "rx_gain_db": args.rx_gain_db,
        "tx_gain_db": args.tx_gain_db,
        "amplitude": args.amplitude,
        "stream_batch_packets": args.stream_batch_packets,
        "stream_prefetch_batches": args.stream_prefetch_batches,
        "tx_strategy": args.tx_strategy,
        "rx_duration_s": rx_duration_s,
        "minimum_reception_percent": args.minimum_reception_percent,
        "receiver_command": receiver_command,
        "transmitter_command": transmitter_command,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return 0

    rx_dir.mkdir(parents=True, exist_ok=False)
    tx_dir.mkdir()
    config_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (run_dir / "run-plan.json").write_text(
        json.dumps(plan, indent=2) + "\n", encoding="utf-8"
    )

    rx_log_path = rx_dir / "process.log"
    tx_log_path = tx_dir / "process.log"
    with rx_log_path.open("w", encoding="utf-8") as rx_log:
        started_utc = datetime.now(timezone.utc).isoformat()
        receiver = subprocess.Popen(
            receiver_command,
            stdout=rx_log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            wait_ready(receiver, rx_log_path)
            with tx_log_path.open("w", encoding="utf-8") as tx_log:
                transmitter = subprocess.run(
                    transmitter_command,
                    stdout=tx_log,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )
            for remote_path, local_name in (
                (remote_tx_first, "first-packet.npz"),
                (remote_tx_state, "tx-state.json"),
            ):
                subprocess.run(
                    ["scp", f"{args.tx_host}:{remote_path}", str(tx_dir / local_name)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            subprocess.run(
                ["ssh", args.tx_host, "rm", "-f", remote_tx_first, remote_tx_state],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            rx_code = receiver.wait(timeout=rx_duration_s + 10.0)
        except BaseException:
            receiver.terminate()
            receiver.wait(timeout=10.0)
            raise
    finished_utc = datetime.now(timezone.utc).isoformat()

    features = rx_dir / "features.jsonl"
    csi = rx_dir / "he_ltf_csi.cf32"
    frames = count_nonempty_lines(features)
    expected_csi_bytes = frames * CSI_ELEMENTS * BYTES_PER_COMPLEX64
    actual_csi_bytes = csi.stat().st_size if csi.exists() else 0
    counters: list[int] = []
    if features.exists():
        counters = [
            int(json.loads(line)["packet_counter"])
            for line in features.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    missing = sorted(set(range(args.num_packets)) - set(counters))
    expected_counters = set(range(args.num_packets))
    received_expected = expected_counters.intersection(counters)
    unexpected = sorted(set(counters) - expected_counters)
    duplicate_count = len(counters) - len(set(counters))
    reception_percent = 100.0 * len(received_expected) / args.num_packets
    result = {
        "schema": "alb_he_ndp_like_rf_smoke_result_v1",
        "label": label,
        "started_utc": started_utc,
        "finished_utc": finished_utc,
        "experiment_id": experiment_id,
        "session_id": args.session_id,
        "detector_threshold": args.detector_threshold,
        "period_ms": args.period_ms,
        "rx_gain_db": args.rx_gain_db,
        "tx_gain_db": args.tx_gain_db,
        "amplitude": args.amplitude,
        "tx_strategy": args.tx_strategy,
        "tx_exit_code": transmitter.returncode,
        "rx_exit_code": rx_code,
        "requested_packets": args.num_packets,
        "saved_frames": frames,
        "reception_percent": round(reception_percent, 3),
        "minimum_reception_percent": args.minimum_reception_percent,
        "accepted": reception_percent >= args.minimum_reception_percent,
        "received_counters": counters,
        "missing_counters": missing,
        "unexpected_counters": unexpected,
        "duplicate_counter_count": duplicate_count,
        "csi_bytes": actual_csi_bytes,
        "expected_csi_bytes": expected_csi_bytes,
        "jsonl_cf32_closure_ok": actual_csi_bytes == expected_csi_bytes,
        "run_dir": str(run_dir),
    }
    (run_dir / "result.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, indent=2))
    return int(
        transmitter.returncode != 0
        or rx_code != 0
        or not result["jsonl_cf32_closure_ok"]
        or not result["accepted"]
    )


if __name__ == "__main__":
    raise SystemExit(main())
