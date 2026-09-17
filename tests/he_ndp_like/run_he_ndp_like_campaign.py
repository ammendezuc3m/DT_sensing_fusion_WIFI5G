#!/usr/bin/env python3
"""Run a spaced HE NDP-like campaign through the parent sync framework.

This is a convenience campaign layer. Each item is an independent canonical
``wifi_bf_like`` framework run with its own run_id, manifests and checksums.
Hardware identity remains in the ignored parent inventory.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PARENT_ROOT = REPO_ROOT.parent
STORAGE_ROOT = Path("/srv/sync-experiments")
CAMPAIGN_ROOT = STORAGE_ROOT / "he-ndp-like-campaigns"
SUMMARIZER = REPO_ROOT / "tests/he_ndp_like/summarize_he_ndp_like_campaign.py"


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_iso(value: float | None = None) -> str:
    return datetime.fromtimestamp(
        time.time() if value is None else value,
        timezone.utc,
    ).isoformat()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--campaign-minutes", type=float, default=15.0)
    parser.add_argument("--num-packets", type=int, default=590)
    parser.add_argument("--period-ms", type=float, default=100.0)
    parser.add_argument(
        "--bandwidth-mhz",
        type=int,
        choices=(20, 40),
        default=40,
        help="HE/NDP-like PHY channel bandwidth in MHz (default: 40).",
    )

    parser.add_argument("--detector-threshold", type=float, default=0.90)
    parser.add_argument("--rx-gain-db", type=float, default=60.0)
    parser.add_argument("--tx-gain-db", type=float, default=65.0)
    parser.add_argument("--amplitude", type=float, default=0.80)
    parser.add_argument("--minimum-reception-percent", type=float, default=80.0)
    parser.add_argument("--rx-quiet-seconds", type=float, default=2.0)
    parser.add_argument("--rx-max-drain-seconds", type=float, default=10.0)
    parser.add_argument(
        "--inventory",
        type=Path,
        default=PARENT_ROOT / "config/inventory.local.yaml",
    )
    parser.add_argument(
        "--profile",
        type=Path,
        default=PARENT_ROOT / "profiles/wifi_bf_like.yaml",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if re.fullmatch(r"[A-Za-z0-9_.-]+", args.label) is None:
        parser.error("--label may contain only letters, digits, dot, _ and -")
    if args.runs < 1 or args.num_packets < 1:
        parser.error("--runs and --num-packets must be positive")
    if args.campaign_minutes <= 0 or args.period_ms <= 0:
        parser.error("--campaign-minutes and --period-ms must be positive")
    if not 0.0 <= args.detector_threshold <= 1.0:
        parser.error("--detector-threshold must be in [0,1]")
    if not 0.0 <= args.minimum_reception_percent <= 100.0:
        parser.error("--minimum-reception-percent must be in [0,100]")
    if args.rx_quiet_seconds <= 0 or args.rx_max_drain_seconds <= 0:
        parser.error("RX drain intervals must be positive")
    return args


def campaign_plan(args: argparse.Namespace, start: float) -> dict:
    slot_seconds = args.campaign_minutes * 60.0 / args.runs
    return {
        "schema": "alb_he_ndp_like_framework_campaign_v1",
        "label": args.label,
        "created_utc": utc_iso(start),
        "profile": f"alb_he_ndp_like_siso_{args.bandwidth_mhz}mhz_v1",
        "bandwidth_mhz": args.bandwidth_mhz,
        "sample_rate_hz": args.bandwidth_mhz * 1_000_000,
        "hardware_rate_hz": args.bandwidth_mhz * 1_024_000,
        "framework_profile": "wifi_bf_like",
        "runs": args.runs,
        "campaign_minutes": args.campaign_minutes,
        "num_packets_per_run": args.num_packets,
        "period_ms": args.period_ms,
        "detector_threshold": args.detector_threshold,
        "rx_gain_db": args.rx_gain_db,
        "tx_gain_db": args.tx_gain_db,
        "amplitude": args.amplitude,
        "minimum_reception_percent": args.minimum_reception_percent,
        "rx_quiet_seconds": args.rx_quiet_seconds,
        "rx_max_drain_seconds": args.rx_max_drain_seconds,
        "schedule_utc": [
            utc_iso(start + index * slot_seconds)
            for index in range(args.runs)
        ],
        "topology": {
            "tx": "pc3pc4 / N310 / identity from local inventory",
            "rx": "pc2 / B210 / identity from local inventory",
        },
        "artifacts": {
            "canonical_runs": "runs/<run_id>",
            "features": "rx_wifi/features.jsonl",
            "csi": f"rx_wifi/csi.cf32, complex64 [N,8,{122 if args.bandwidth_mhz == 20 else 242}]",
            "summary": "results.csv",
        },
    }


def framework_command(
    args: argparse.Namespace,
    run_label: str,
) -> list[str]:
    return [
        "/usr/bin/python3", "-m", "sync_framework.cli",
        "--inventory", str(args.inventory),
        "--format", "json",
        "experiment", "run", str(args.profile),
        "--param", f"label={run_label}",
        "--param", f"num_packets={args.num_packets}",
        "--param", f"bf_period_ms={args.period_ms}",
        "--param", f"bf_bandwidth_mhz={args.bandwidth_mhz}",
        "--param", f"bf_detector_threshold={args.detector_threshold}",
        "--param", f"bf_rx_gain_db={args.rx_gain_db}",
        "--param", f"bf_tx_gain_db={args.tx_gain_db}",
        "--param", f"bf_tx_amplitude={args.amplitude}",
        "--param", (
            "minimum_bf_reception_ratio="
            f"{args.minimum_reception_percent / 100.0}"
        ),
        "--param", f"rx_quiet_s={args.rx_quiet_seconds}",
        "--param", f"rx_max_drain_s={args.rx_max_drain_seconds}",
        "--inference", "dummy",
        "--allow-hardware-receive",
        "--allow-rf-transmit",
    ]


def summarize(campaign_dir: Path) -> None:
    completed = subprocess.run(
        ["/usr/bin/python3", str(SUMMARIZER), str(campaign_dir)],
        check=False,
        text=True,
        capture_output=True,
    )
    if completed.returncode != 0:
        print(f"SUMMARY_ERROR | {completed.stderr.strip()}", flush=True)


def existing_run_numbers(runs_dir: Path) -> set[int]:
    numbers: set[int] = set()
    for path in runs_dir.glob("run-*.json"):
        match = re.match(r"run-(\d+)\.json$", path.name)
        if match:
            numbers.add(int(match.group(1)))
    return numbers


def decode_cli_result(stdout: str) -> dict:
    try:
        value = json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("framework did not return a JSON result") from exc
    if not isinstance(value, dict) or "run_id" not in value:
        raise RuntimeError("framework result does not identify a run")
    return value


def locate_framework_run(run_label: str) -> dict:
    candidates: list[tuple[int, Path, dict]] = []
    for run_dir in (STORAGE_ROOT / "runs").glob("run_*"):
        plan_path = run_dir / ".control/plan.json"
        if not plan_path.is_file():
            continue
        try:
            plan = json.loads(plan_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if plan.get("parameters", {}).get("label") != run_label:
            continue
        candidates.append((plan_path.stat().st_mtime_ns, run_dir, plan))
    if not candidates:
        raise RuntimeError(f"cannot locate framework run for label {run_label}")
    _, run_dir, _ = max(candidates)
    state_path = run_dir / ".control/state.json"
    state = (
        json.loads(state_path.read_text(encoding="utf-8"))
        if state_path.is_file()
        else {}
    )
    return {
        "run_id": run_dir.name,
        "run_dir": str(run_dir),
        "dataset_state": state.get("state", "UNKNOWN"),
    }


def main() -> int:
    args = arguments()
    campaign_dir = CAMPAIGN_ROOT / args.label
    plan_path = campaign_dir / "campaign-plan.json"
    if args.resume:
        if not plan_path.is_file():
            raise SystemExit("--resume requires an existing campaign-plan.json")
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        for argument, key in (
            ("runs", "runs"),
            ("campaign_minutes", "campaign_minutes"),
            ("num_packets", "num_packets_per_run"),
            ("period_ms", "period_ms"),
            ("detector_threshold", "detector_threshold"),
            ("rx_gain_db", "rx_gain_db"),
            ("tx_gain_db", "tx_gain_db"),
            ("amplitude", "amplitude"),
            ("minimum_reception_percent", "minimum_reception_percent"),
            ("rx_quiet_seconds", "rx_quiet_seconds"),
            ("rx_max_drain_seconds", "rx_max_drain_seconds"),
        ):
            setattr(args, argument, plan[key])
        args.bandwidth_mhz = int(plan.get("bandwidth_mhz", 40))
        if args.bandwidth_mhz not in (20, 40):
            raise SystemExit(
                f"invalid bandwidth_mhz in campaign-plan.json: {args.bandwidth_mhz}"
            )

        schedule = [
            datetime.fromisoformat(value).timestamp()
            for value in plan["schedule_utc"]
        ]
    else:
        if campaign_dir.exists():
            raise SystemExit(f"campaign already exists: {campaign_dir}")
        plan = campaign_plan(args, time.time())
        schedule = [
            datetime.fromisoformat(value).timestamp()
            for value in plan["schedule_utc"]
        ]

    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        print(json.dumps(framework_command(args, "run-001-DRYRUN"), indent=2))
        return 0

    if not args.inventory.is_file():
        raise SystemExit(f"local inventory does not exist: {args.inventory}")
    if not args.profile.is_file():
        raise SystemExit(f"framework profile does not exist: {args.profile}")
    if not args.resume:
        (campaign_dir / "runs").mkdir(parents=True)
        plan_path.write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    runs_dir = campaign_dir / "runs"
    completed_runs = existing_run_numbers(runs_dir)
    lock_path = STORAGE_ROOT / "campaigns/.wifi_hardware_campaign.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    env = dict(os.environ)
    env["PYTHONPATH"] = str(PARENT_ROOT / "src")
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("another WiFi/BF hardware campaign holds the lock")
        lock.seek(0)
        lock.truncate()
        lock.write(f"{args.label} pid={os.getpid()}\n")
        lock.flush()
        for run_number, scheduled in enumerate(schedule, start=1):
            if run_number in completed_runs:
                print(
                    f"CAMPAIGN_SKIP | run={run_number} | reason=already_recorded",
                    flush=True,
                )
                continue
            delay = scheduled - time.time()
            if delay > 0:
                print(
                    f"CAMPAIGN_WAIT | run={run_number}/{args.runs} | seconds={delay:.1f}",
                    flush=True,
                )
                time.sleep(delay)
            run_label = f"{args.label}-r{run_number:03d}-{utc_stamp()}"
            command = framework_command(args, run_label)
            print(
                f"CAMPAIGN_RUN | run={run_number}/{args.runs} | label={run_label}",
                flush=True,
            )
            completed = subprocess.run(
                command,
                cwd=PARENT_ROOT,
                env=env,
                text=True,
                capture_output=True,
                check=False,
            )
            driver_log = campaign_dir / f"run-{run_number:03d}-driver.log"
            driver_log.write_text(
                completed.stdout + completed.stderr,
                encoding="utf-8",
            )
            if completed.returncode == 0:
                result = decode_cli_result(completed.stdout)
            else:
                failures += 1
                result = locate_framework_run(run_label)
            result["framework_exit_code"] = completed.returncode
            result["campaign_run_number"] = run_number
            (runs_dir / f"run-{run_number:03d}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(
                f"CAMPAIGN_RESULT | run={run_number}/{args.runs} "
                f"| exit_code={completed.returncode}",
                flush=True,
            )
            summarize(campaign_dir)
    summarize(campaign_dir)
    print(
        f"CAMPAIGN_COMPLETE | failures={failures} | output={campaign_dir}",
        flush=True,
    )
    return int(failures > 0)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        raise SystemExit(2)
