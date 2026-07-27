#!/usr/bin/env python3
"""Run a bounded, spaced N310-to-B210 WiFi or BF-like mini-campaign."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
STORAGE_ROOT = Path("/srv/sync-experiments")
REMOTE_STORAGE = Path("/mnt/sync-experiments")
PC2_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
PC3_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
PC3_PYTHON = PC3_REPO / ".venv_uhd/bin/python"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_iso(value: float | None = None) -> str:
    return datetime.fromtimestamp(
        time.time() if value is None else value,
        timezone.utc,
    ).isoformat()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--waveform", choices=("wifi", "bf"), required=True)
    parser.add_argument("--campaign-minutes", type=float, default=15.0)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--num-packets", type=int, default=590)
    parser.add_argument("--detector-threshold", type=float, default=0.70)
    parser.add_argument("--period-ms", type=float, default=100.0)
    parser.add_argument("--campaign-id")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.campaign_minutes <= 0 or args.runs < 1 or args.num_packets < 1:
        parser.error("campaign duration, runs and packets must be positive")
    if not 0 <= args.detector_threshold <= 1:
        parser.error("--detector-threshold must be in [0, 1]")
    if args.period_ms <= 0:
        parser.error("--period-ms must be positive")
    return args


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())


def wait_ready(process: subprocess.Popen, log_path: Path) -> None:
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"receiver exited before readiness with {process.returncode}"
            )
        try:
            if "STATUS | rate=" in log_path.read_text(
                encoding="utf-8",
                errors="replace",
            ):
                return
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError("receiver readiness timeout")


def write_config(
    path: Path,
    remote_run: Path,
    waveform: str,
    threshold: float,
    experiment_id: int,
) -> None:
    source_name = (
        "wifi_beacon_online.json"
        if waveform == "wifi"
        else "bf_like_golay52_online.json"
    )
    config = json.loads(
        (REPO_ROOT / "configs/pipelines" / source_name).read_text(
            encoding="utf-8"
        )
    )
    config["input"].update(
        {
            "device_args": "serial=CHANGE_ME_USRP_SERIAL",
            "gain_db": 60.0,
            "channel": 0,
            "antenna": "RX2",
        }
    )
    config["waveform_config"]["detector"]["metric_threshold"] = threshold
    config["waveform_config"]["filters"]["experiment_id"] = experiment_id
    output = config["output"]
    output.update(
        {
            "write_features": True,
            "feature_path": str(remote_run / "features.jsonl"),
            "write_csi_raw": True,
            "csi_raw_path": str(remote_run / "csi.cf32"),
            "csi_elements_per_frame": 52 if waveform == "wifi" else 416,
            "write_timings": True,
            "frame_timing_path": str(remote_run / "frame-timings.jsonl"),
            "block_timing_path": str(remote_run / "block-timings.jsonl"),
        }
    )
    path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def tx_command(
    args: argparse.Namespace,
    experiment_id: int,
    remote_run: Path,
) -> list[str]:
    command = [
        "ssh",
        "pc3pc4",
        "env",
        f"PYTHONPATH={PC3_REPO}:/usr/local/lib/python3.10/site-packages",
        str(PC3_PYTHON),
        "-u",
        "-m",
        "src.python.wifi_sensing.tx_wifi_usrp",
        "--mode",
        "beacon" if args.waveform == "wifi" else "bf",
        "--device-args",
        "type=n3xx,addr=N310_DATA_ADDR,master_clock_rate=122.88e6",
        "--freq",
        "2.462e9",
        "--rate",
        "20e6",
        "--hardware-rate",
        "20.48e6",
        "--bandwidth",
        "20e6",
        "--skip-bandwidth-setting",
        "--gain",
        "65",
        "--channel",
        "0",
        "--antenna",
        "TX/RX",
        "--amplitude",
        "0.80",
        "--num-packets",
        str(args.num_packets),
        "--experiment-id",
        str(experiment_id),
        "--transmitter-id",
        "1",
        "--tx-strategy",
        "timed" if args.waveform == "wifi" else "streamed",
        "--stream-batch-packets",
        "20",
        "--start-delay-sec",
        "2",
        "--progress-every",
        "50",
        "--save-first-npz",
        str(remote_run / "first-packet.npz"),
        "--local-json",
        str(remote_run / "tx-state.json"),
    ]
    if args.waveform == "wifi":
        command.extend(
            [
                "--wifi-channel",
                "11",
                "--ssid",
                "USRP_CHANNEL11",
                "--bssid",
                "02:11:22:33:44:55",
                "--beacon-interval-tu",
                "100",
            ]
        )
    else:
        command.extend(
            [
                "--period-ms",
                str(args.period_ms),
                "--session-id",
                "1",
                "--receiver-group-id",
                "0",
                "--bf-profile-id",
                "2",
                "--training-sequence-id",
                "0x5201",
                "--num-bf-ltf",
                "8",
            ]
        )
    return command


def append_result(path: Path, row: dict) -> None:
    fields = [
        "run",
        "scheduled_utc",
        "started_utc",
        "finished_utc",
        "tx_exit_code",
        "rx_exit_code",
        "requested_packets",
        "saved_packets",
        "reception_percent",
        "run_dir",
    ]
    new_file = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        target.flush()
        os.fsync(target.fileno())


def run_one(
    args: argparse.Namespace,
    campaign_dir: Path,
    run_number: int,
    scheduled: float,
) -> None:
    experiment_id = int((time.time_ns() + run_number) % 65535) or 1
    run_dir = campaign_dir / "runs" / f"run-{run_number:02d}-{utc_stamp()}"
    run_dir.mkdir(parents=True)
    remote_run = REMOTE_STORAGE / run_dir.relative_to(STORAGE_ROOT)
    config_path = run_dir / "effective-config.json"
    write_config(
        config_path,
        remote_run,
        args.waveform,
        args.detector_threshold,
        experiment_id,
    )
    nominal_period_ms = (
        102.4 if args.waveform == "wifi" else args.period_ms
    )
    tx_duration_s = args.num_packets * nominal_period_ms / 1000.0
    rx_duration_s = tx_duration_s + 30.0
    receiver_command = [
        "ssh",
        "pc2",
        "/usr/bin/python3",
        "-u",
        str(PC2_REPO / "tests/bf_like/campaign/run_receiver_for_duration.py"),
        "--binary",
        str(PC2_REPO / "build/cpp/online_waveform_pipeline"),
        "--config",
        str(remote_run / "effective-config.json"),
        "--cwd",
        str(PC2_REPO),
        "--duration-s",
        str(rx_duration_s),
    ]
    transmitter_command = tx_command(args, experiment_id, remote_run)
    (run_dir / "run-plan.json").write_text(
        json.dumps(
            {
                "waveform": args.waveform,
                "experiment_id": experiment_id,
                "scheduled_utc": utc_iso(scheduled),
                "receiver_command": receiver_command,
                "transmitter_command": transmitter_command,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    started = time.time()
    with (
        (run_dir / "rx.log").open("w", encoding="utf-8") as rx_log,
        (run_dir / "tx.log").open("w", encoding="utf-8") as tx_log,
    ):
        receiver = subprocess.Popen(
            receiver_command,
            stdout=rx_log,
            stderr=subprocess.STDOUT,
        )
        try:
            wait_ready(receiver, run_dir / "rx.log")
            transmitter = subprocess.run(
                transmitter_command,
                stdout=tx_log,
                stderr=subprocess.STDOUT,
                check=False,
            )
            rx_code = receiver.wait()
        except BaseException:
            receiver.terminate()
            receiver.wait(timeout=10)
            raise
    finished = time.time()
    saved = line_count(run_dir / "features.jsonl")
    append_result(
        campaign_dir / "results.csv",
        {
            "run": run_number,
            "scheduled_utc": utc_iso(scheduled),
            "started_utc": utc_iso(started),
            "finished_utc": utc_iso(finished),
            "tx_exit_code": transmitter.returncode,
            "rx_exit_code": rx_code,
            "requested_packets": args.num_packets,
            "saved_packets": saved,
            "reception_percent": round(100.0 * saved / args.num_packets, 3),
            "run_dir": str(run_dir),
        },
    )


def main() -> int:
    args = arguments()
    campaign_id = args.campaign_id or (
        f"{args.waveform}{args.num_packets}_mini_{utc_stamp()}"
    )
    campaign_dir = STORAGE_ROOT / "link-mini-campaigns" / campaign_id
    campaign_start = time.time()
    slot_seconds = args.campaign_minutes * 60.0 / args.runs
    schedule = [
        campaign_start + index * slot_seconds
        for index in range(args.runs)
    ]
    plan = {
        "campaign_id": campaign_id,
        "waveform": args.waveform,
        "campaign_minutes": args.campaign_minutes,
        "runs": args.runs,
        "num_packets": args.num_packets,
        "detector_threshold": args.detector_threshold,
        "period_ms": 102.4 if args.waveform == "wifi" else args.period_ms,
        "schedule_utc": [utc_iso(value) for value in schedule],
        "topology": {
            "tx": "N310 CHANGE_ME_N310_SERIAL via pc3pc4, RF0/TX-RX",
            "rx": "B210 CHANGE_ME_USRP_SERIAL via pc2, channel 0/RX2",
        },
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    campaign_dir.mkdir(parents=True, exist_ok=False)
    (campaign_dir / "campaign-plan.json").write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lock_path = STORAGE_ROOT / "campaigns" / ".wifi_hardware_campaign.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another WiFi/BF hardware campaign holds the lock")
        lock.seek(0)
        lock.truncate()
        lock.write(f"{campaign_id} pid={os.getpid()}\n")
        lock.flush()
        for run_number, scheduled in enumerate(schedule, start=1):
            delay = scheduled - time.time()
            if delay > 0:
                time.sleep(delay)
            run_one(args, campaign_dir, run_number, scheduled)
        end_delay = campaign_start + args.campaign_minutes * 60.0 - time.time()
        if end_delay > 0:
            time.sleep(end_delay)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", flush=True)
        raise SystemExit(2)
