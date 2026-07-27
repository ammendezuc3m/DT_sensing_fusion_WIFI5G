#!/usr/bin/env python3
"""Run spaced BF-like timing/recovery experiments from Spark.

All campaign files live below /srv/sync-experiments/bf-campaigns. The two
hardware nodes see the same data below /mnt/sync-experiments.
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_STORAGE = Path("/srv/sync-experiments")
REMOTE_STORAGE = Path("/mnt/sync-experiments")
PC2_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
PC3_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
CSI_ELEMENTS = 8 * 52


def hashlib_sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_iso(timestamp: float | None = None) -> str:
    return datetime.fromtimestamp(timestamp or time.time(), timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cycles", type=int, default=3)
    parser.add_argument("--active-hours", type=int, default=4)
    parser.add_argument("--runs-per-hour", type=int, default=10)
    parser.add_argument("--num-packets", type=int, default=590)
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--period-ms", type=float, default=100.0)
    parser.add_argument("--detector-threshold", type=float, default=0.85)
    parser.add_argument("--cycle-gap-minutes", type=float, default=60.0)
    parser.add_argument("--max-jitter-s", type=float, default=120.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--campaign-id")
    parser.add_argument("--storage-root", type=Path, default=LOCAL_STORAGE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.cycles, args.active_hours, args.runs_per_hour, args.num_packets) < 1:
        parser.error("cycle/run/packet counts must be positive")
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    if args.period_ms <= 0:
        parser.error("--period-ms must be positive")
    if not 0 <= args.detector_threshold <= 1:
        parser.error("--detector-threshold must be between 0 and 1")
    if args.max_jitter_s < 0:
        parser.error("--max-jitter-s cannot be negative")
    return args


def schedule(args: argparse.Namespace, campaign_id: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    start = time.time()
    slot_width = 3600.0 / args.runs_per_hour
    jitter_limit = min(args.max_jitter_s, max(0.0, slot_width - 150.0))
    cycle_span = args.active_hours * 3600 + args.cycle_gap_minutes * 60
    result = []
    for cycle in range(1, args.cycles + 1):
        for hour in range(1, args.active_hours + 1):
            for slot in range(1, args.runs_per_hour + 1):
                target = (
                    start
                    + (cycle - 1) * cycle_span
                    + (hour - 1) * 3600
                    + (slot - 1) * slot_width
                    + rng.uniform(0, jitter_limit)
                )
                result.append(
                    {
                        "cycle": cycle,
                        "active_hour": hour,
                        "slot": slot,
                        "scheduled_timestamp": target,
                        "scheduled_utc": utc_iso(target),
                        "label_prefix": f"{campaign_id}_c{cycle:03d}_h{hour:02d}_s{slot:02d}",
                    }
                )
    return result


def remote_path(local_path: Path, storage_root: Path) -> Path:
    return REMOTE_STORAGE / local_path.relative_to(storage_root)


def write_effective_config(path: Path, execution_dir: Path, threshold: float, experiment_id: int) -> None:
    source = REPO_ROOT / "configs/pipelines/bf_like_golay52_online.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    config["waveform_config"]["detector"]["metric_threshold"] = threshold
    config["waveform_config"]["filters"]["experiment_id"] = experiment_id
    output = config["output"]
    output.update(
        {
            "write_features": True,
            "feature_path": str(execution_dir / "features.jsonl"),
            "write_csi_raw": True,
            "csi_raw_path": str(execution_dir / "csi.cf32"),
            "csi_elements_per_frame": CSI_ELEMENTS,
            "write_timings": True,
            "frame_timing_path": str(execution_dir / "frame-timings.jsonl"),
            "block_timing_path": str(execution_dir / "block-timings.jsonl"),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def wait_ready(process: subprocess.Popen, log_path: Path, timeout_s: float = 30) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"BF receiver exited before readiness: {process.returncode}")
        try:
            if "STATUS | rate=" in log_path.read_text(encoding="utf-8", errors="replace"):
                return
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError("BF receiver did not become ready in 30 seconds")


def append_result(path: Path, row: dict) -> None:
    fields = [
        "cycle", "active_hour", "slot", "label", "scheduled_utc", "started_utc",
        "finished_utc", "duration_s", "rx_exit_code", "tx_exit_codes", "run_dir",
    ]
    new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=fields, delimiter="\t")
        if new:
            writer.writeheader()
        writer.writerow(row)
        target.flush()
        os.fsync(target.fileno())


def run_one(args: argparse.Namespace, item: dict, campaign_dir: Path, index: int) -> None:
    label = f"{item['label_prefix']}_{utc_stamp()}"
    run_dir = campaign_dir / "runs" / label
    rx_dir = run_dir / "rx_bf"
    tx_dir = run_dir / "tx_bf"
    rx_dir.mkdir(parents=True)
    tx_dir.mkdir()
    remote_run = remote_path(run_dir, args.storage_root)
    experiment_id = int(time.time()) + index
    effective = run_dir / "effective-config.json"
    write_effective_config(
        effective, remote_run / "rx_bf", args.detector_threshold, experiment_id
    )
    tx_duration = args.num_packets * args.period_ms / 1000.0
    rx_duration = 35.0 + args.repetitions * tx_duration
    helper = PC3_REPO / "tests/bf_like/campaign/run_receiver_for_duration.py"
    rx_command = [
        "ssh", "pc3pc4", "/usr/bin/python3", "-u", str(helper),
        "--binary", str(PC3_REPO / "build/cpp/online_waveform_pipeline"),
        "--config", str(remote_run / "effective-config.json"),
        "--cwd", str(PC3_REPO),
        "--duration-s", str(rx_duration),
    ]
    plan = {
        "schema": "bf_timing_run_v1",
        "label": label,
        "experiment_id": experiment_id,
        "num_packets": args.num_packets,
        "repetitions": args.repetitions,
        "period_ms": args.period_ms,
        "detector_threshold": args.detector_threshold,
        "rx_command": rx_command,
        "tx_commands": [],
        "created_utc": utc_iso(),
        "effective_config_sha256": hashlib_sha256(effective),
    }
    plan_path = run_dir / "run-plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    started = time.time()
    tx_codes: list[int] = []
    with (rx_dir / "process.log").open("w", encoding="utf-8") as rx_log:
        receiver = subprocess.Popen(rx_command, stdout=rx_log, stderr=subprocess.STDOUT)
        try:
            wait_ready(receiver, rx_dir / "process.log")
            for repetition in range(args.repetitions):
                tx_command = [
                    "ssh", "pc2", "env", f"PYTHONPATH={PC2_REPO}", "/usr/bin/python3", "-u",
                    str(PC2_REPO / "tests/bf_like/python/tx_finite_bf_like.py"),
                    "--serial", "CHANGE_ME_USRP_SERIAL", "--freq", "2.462e9", "--rate", "20e6",
                    "--bandwidth", "20e6", "--gain", "76", "--amplitude", "0.68",
                    "--period-ms", str(args.period_ms), "--num-packets", str(args.num_packets),
                    "--experiment-id", str(experiment_id), "--session-id", "1",
                    "--transmitter-id", "1", "--receiver-group-id", "0",
                    "--profile-id", "2", "--training-sequence-id", "0x5201",
                ]
                plan["tx_commands"].append(tx_command)
                with (tx_dir / f"repetition-{repetition + 1:02d}.log").open("w", encoding="utf-8") as tx_log:
                    result = subprocess.run(tx_command, stdout=tx_log, stderr=subprocess.STDOUT, check=False)
                tx_codes.append(result.returncode)
                if result.returncode != 0:
                    break
            rx_code = receiver.wait()
        except Exception:
            receiver.terminate()
            receiver.wait(timeout=10)
            raise
    finished = time.time()
    plan.update({"rx_exit_code": rx_code, "tx_exit_codes": tx_codes, "finished_utc": utc_iso(finished)})
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    append_result(
        campaign_dir / "results.tsv",
        {
            "cycle": item["cycle"], "active_hour": item["active_hour"], "slot": item["slot"],
            "label": label, "scheduled_utc": item["scheduled_utc"], "started_utc": utc_iso(started),
            "finished_utc": utc_iso(finished), "duration_s": round(finished - started, 3),
            "rx_exit_code": rx_code, "tx_exit_codes": ",".join(map(str, tx_codes)), "run_dir": str(run_dir),
        },
    )


def main() -> int:
    args = arguments()
    seed = args.seed if args.seed is not None else int(time.time_ns() & 0xFFFFFFFF)
    campaign_id = args.campaign_id or f"bf{args.num_packets}_timing_{utc_stamp()}"
    items = schedule(args, campaign_id, seed)
    campaign_dir = args.storage_root / "bf-campaigns" / campaign_id
    plan = {
        "schema": "bf_timing_campaign_v1", "campaign_id": campaign_id,
        "created_utc": utc_iso(), "cycles": args.cycles, "active_hours": args.active_hours,
        "runs_per_hour": args.runs_per_hour, "total_runs": len(items),
        "num_packets": args.num_packets, "repetitions": args.repetitions,
        "period_ms": args.period_ms, "detector_threshold": args.detector_threshold,
        "cycle_gap_minutes": args.cycle_gap_minutes, "max_jitter_s": args.max_jitter_s,
        "seed": seed, "schedule": items,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    campaign_dir.mkdir(parents=True, exist_ok=False)
    (campaign_dir / "campaign-plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    lock_path = args.storage_root / "campaigns" / ".wifi_hardware_campaign.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another WiFi/BF hardware campaign holds the global lock")
        lock.seek(0)
        lock.truncate()
        lock.write(f"{campaign_id} pid={os.getpid()}\n")
        lock.flush()
        for index, item in enumerate(items):
            delay = item["scheduled_timestamp"] - time.time()
            if delay > 0:
                time.sleep(delay)
            run_one(args, item, campaign_dir, index)
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("summarize_bf_timing_campaign.py")), str(campaign_dir)],
        check=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
