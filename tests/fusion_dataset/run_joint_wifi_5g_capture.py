#!/usr/bin/env python3
"""Run one labeled, bounded joint WiFi beacon + 5G SSB dataset capture."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from src.python.fusion_dataset.dataset_postprocess import postprocess_run


REPO_ROOT = Path(__file__).resolve().parents[2]
LOCAL_STORAGE = Path("/srv/sync-experiments")
REMOTE_STORAGE = Path("/mnt/sync-experiments")
PC2_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
PC3_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
PC1_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
PC2_PYTHON = Path("/usr/bin/python3")
PC2_PYTHONPATH = str(PC2_REPO)
PC3_UHD_PYTHON = PC3_REPO / ".venv_uhd/bin/python"
PC3_PYTHONPATH = f"{PC3_REPO}:/usr/local/lib/python3.10/site-packages"
PC1_UHD_PYTHON = Path(
    "/path/to/5g-venv/bin/python"
)
PC1_PYTHONPATH = str(PC1_REPO)
BEACON_PERIOD_SECONDS = 100 * 1024e-6
SSB_BLOCK_SECONDS = 20e-3
OBSERVED_VALID_SSB_PER_SECOND = 34.0
TARGET_SSB_PER_BEACON = 5
N310_INITIALIZATION_BUDGET_SECONDS = 45.0
TESTBED1_BLOCKED_POSITIONS = {"R3C3", "R3C4", "R4C3", "R4C4"}


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_label(value: str) -> str:
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
    normalized = normalized.strip("-._")
    if not normalized:
        raise ValueError("label becomes empty after normalization")
    return normalized[:80]


def canonical_position(value: str, testbed_id: str | None) -> str:
    if testbed_id != "testbed1":
        return safe_label(value)
    match = re.fullmatch(r"R([2-8])C([2-7])", value.strip().upper())
    if match is None:
        raise ValueError(
            "testbed1 positions must use R<row>C<column>, with rows 2..8 "
            "and columns 2..7; example: R5C6"
        )
    position = f"R{match.group(1)}C{match.group(2)}"
    if position in TESTBED1_BLOCKED_POSITIONS:
        raise ValueError(f"{position} is blocked in the testbed1 map")
    return position


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--position", required=True)
    parser.add_argument(
        "--condition",
        choices=("empty", "occupied_static", "occupied_moving", "other"),
        default="occupied_static",
    )
    parser.add_argument("--subject-id", default="anonymous")
    parser.add_argument("--notes", default="")
    parser.add_argument("--num-beacons", type=int, default=1000)
    parser.add_argument(
        "--status-every-beacons",
        type=int,
        default=50,
        help="Print joint capture progress after this many transmitted beacons.",
    )
    parser.add_argument("--detector-threshold", type=float, default=0.70)
    parser.add_argument(
        "--wifi-rx-gain",
        type=float,
        default=60.0,
        help="B210 receive gain in dB on Pablosito.",
    )
    parser.add_argument(
        "--wifi-tx-gain",
        type=float,
        default=65.0,
        help="N310 transmit gain in dB.",
    )
    parser.add_argument(
        "--wifi-tx-amplitude",
        type=float,
        default=0.80,
        help="Digital peak amplitude of the N310 WiFi waveform (0 < value <= 1).",
    )
    parser.add_argument(
        "--wifi-stream-batch-packets",
        type=int,
        default=20,
        help="Beacon periods included in each continuous N310 host buffer.",
    )
    parser.add_argument(
        "--wifi-tx-strategy",
        choices=("timed", "streamed"),
        default="timed",
        help=(
            "N310 scheduling strategy. 'timed' sends each finite beacon PPDU "
            "at a hardware timestamp and avoids continuous-stream underflows."
        ),
    )
    parser.add_argument(
        "--wifi-tx-channel",
        type=int,
        choices=(0, 1, 2, 3),
        default=0,
        help="N310 RF channel: 0..3 map to front-panel RF0..RF3.",
    )
    parser.add_argument(
        "--n310-addr",
        default="N310_DATA_ADDR",
        help=(
            "N310 data-interface address. The matching PC3 SFP+ interface "
            "must be in the same /24 subnet."
        ),
    )
    parser.add_argument("--pre-tx-guard-s", type=float, default=3.0)
    parser.add_argument("--tx-start-delay-s", type=float, default=2.0)
    parser.add_argument("--post-tx-guard-s", type=float, default=2.0)
    parser.add_argument(
        "--n310-initialization-budget-s",
        type=float,
        default=N310_INITIALIZATION_BUDGET_SECONDS,
        help="Receiver-window allowance for N310 initialization.",
    )
    parser.add_argument("--maximum-pair-delta-ms", type=float, default=30.0)
    parser.add_argument(
        "--minimum-wifi-reception-ratio",
        type=float,
        default=0.80,
        help="Fail the capture when fewer than this fraction of beacons is decoded.",
    )
    parser.add_argument(
        "--maximum-consecutive-wifi-loss",
        type=int,
        default=5,
        help="Fail the capture when a missing-counter run exceeds this length.",
    )
    parser.add_argument("--force-nid2", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--force-ncellid", type=int)
    parser.add_argument("--force-ibar-ssb", type=int, default=0)
    parser.add_argument("--run-id")
    parser.add_argument(
        "--testbed-id",
        help=(
            "Optional safe subdirectory below the shared storage root, "
            "for example testbed1."
        ),
    )
    parser.add_argument("--storage-root", type=Path, default=LOCAL_STORAGE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.num_beacons < 1:
        parser.error("--num-beacons must be positive")
    if args.status_every_beacons < 1:
        parser.error("--status-every-beacons must be positive")
    if not 0 <= args.detector_threshold <= 1:
        parser.error("--detector-threshold must be between 0 and 1")
    if args.wifi_rx_gain < 0:
        parser.error("--wifi-rx-gain cannot be negative")
    if args.wifi_tx_gain < 0:
        parser.error("--wifi-tx-gain cannot be negative")
    if not 0 < args.wifi_tx_amplitude <= 1:
        parser.error("--wifi-tx-amplitude must be in (0, 1]")
    if args.wifi_stream_batch_packets < 1:
        parser.error("--wifi-stream-batch-packets must be positive")
    if min(
        args.pre_tx_guard_s,
        args.tx_start_delay_s,
        args.post_tx_guard_s,
        args.n310_initialization_budget_s,
    ) < 0:
        parser.error("guard/start-delay values cannot be negative")
    if args.maximum_pair_delta_ms <= 0:
        parser.error("--maximum-pair-delta-ms must be positive")
    if not 0 < args.minimum_wifi_reception_ratio <= 1:
        parser.error("--minimum-wifi-reception-ratio must be in (0, 1]")
    if args.maximum_consecutive_wifi_loss < 0:
        parser.error("--maximum-consecutive-wifi-loss cannot be negative")
    if args.force_ncellid is not None and not 0 <= args.force_ncellid <= 1007:
        parser.error("--force-ncellid must be in 0..1007")
    return args


def remote_path(path: Path, storage_root: Path) -> Path:
    return REMOTE_STORAGE / path.relative_to(storage_root)


def write_wifi_config(
    output_path: Path,
    remote_rx_dir: Path,
    detector_threshold: float,
    experiment_id: int,
    receiver_gain_db: float,
) -> None:
    source = REPO_ROOT / "configs/pipelines/wifi_beacon_online.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    config["waveform_config"]["detector"]["metric_threshold"] = detector_threshold
    config["waveform_config"]["filters"]["experiment_id"] = experiment_id
    config["input"]["device_args"] = "serial=CHANGE_ME_USRP_SERIAL"
    config["input"]["gain_db"] = receiver_gain_db
    config["output"].update(
        {
            "feature_path": str(remote_rx_dir / "features.jsonl"),
            "csi_raw_path": str(remote_rx_dir / "csi.cf32"),
            "write_timings": True,
            "frame_timing_path": str(remote_rx_dir / "frame-timings.jsonl"),
            "block_timing_path": str(remote_rx_dir / "block-timings.jsonl"),
        }
    )
    output_path.write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def wait_for_text(
    process: subprocess.Popen,
    log_path: Path,
    text: str,
    timeout_s: float,
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"process exited before readiness ({process.returncode}): "
                f"{log_path}"
            )
        try:
            if text in log_path.read_text(
                encoding="utf-8",
                errors="replace",
            ):
                return
        except OSError:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"readiness timeout waiting for {text!r}: {log_path}")


def wait_nfs_stable(paths: list[Path], checks: int = 3) -> None:
    previous = None
    stable = 0
    for _ in range(60):
        current = tuple(path.stat().st_size if path.exists() else -1 for path in paths)
        if current == previous and all(size >= 0 for size in current):
            stable += 1
            if stable >= checks:
                return
        else:
            stable = 0
        previous = current
        time.sleep(0.25)
    raise RuntimeError("NFS outputs did not become stable")


def line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("r", encoding="utf-8") as source:
        return sum(1 for line in source if line.strip())


def read_json_if_available(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def wifi_counter_quality(
    feature_path: Path,
    requested_beacons: int,
) -> dict:
    counters: list[int] = []
    with feature_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                counter = int(json.loads(line)["packet_counter"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"Invalid WiFi packet counter at line {line_number}: {error}"
                ) from error
            counters.append(counter)

    valid = sorted(
        {
            counter
            for counter in counters
            if 0 <= counter < requested_beacons
        }
    )
    valid_set = set(valid)
    missing = [
        counter
        for counter in range(requested_beacons)
        if counter not in valid_set
    ]
    loss_runs: list[list[int]] = []
    for counter in missing:
        if not loss_runs or counter != loss_runs[-1][-1] + 1:
            loss_runs.append([counter])
        else:
            loss_runs[-1].append(counter)

    return {
        "requested_beacons": requested_beacons,
        "decoded_rows": len(counters),
        "unique_valid_packet_counters": len(valid),
        "duplicate_rows": len(counters) - len(set(counters)),
        "out_of_range_rows": sum(
            counter < 0 or counter >= requested_beacons
            for counter in counters
        ),
        "reception_ratio": (
            len(valid) / requested_beacons
            if requested_beacons
            else 0.0
        ),
        "missing_packet_counters": missing,
        "loss_event_count": len(loss_runs),
        "maximum_consecutive_loss": max(
            (len(run) for run in loss_runs),
            default=0,
        ),
    }


def print_capture_progress(
    *,
    sent_beacons: int,
    requested_beacons: int,
    wifi_features: Path,
    ssb_features: Path,
    wifi_process: subprocess.Popen,
    ssb_process: subprocess.Popen,
    phase: str = "TX",
) -> None:
    print(
        "CAPTURE_PROGRESS "
        f"| phase={phase} "
        f"| beacons_sent={sent_beacons}/{requested_beacons} "
        f"| wifi_saved={line_count(wifi_features)} "
        f"| ssb_saved={line_count(ssb_features)} "
        f"| wifi_rx={'running' if wifi_process.poll() is None else 'stopped'} "
        f"| 5g_rx={'running' if ssb_process.poll() is None else 'stopped'}",
        flush=True,
    )


def build_plan(args: argparse.Namespace) -> tuple[dict, Path]:
    testbed_id = safe_label(args.testbed_id) if args.testbed_id else None
    position = canonical_position(args.position, testbed_id)
    safe_label(args.subject_id)
    run_id = args.run_id or f"joint-{position}-{args.num_beacons}-{utc_stamp()}"
    run_id = safe_label(run_id)
    dataset_root = args.storage_root
    if testbed_id:
        dataset_root = dataset_root / testbed_id
    run_dir = dataset_root / "joint-wifi-5g-dataset" / run_id
    tx_duration = args.num_beacons * BEACON_PERIOD_SECONDS
    bounded_rx_duration = (
        args.pre_tx_guard_s
        + args.tx_start_delay_s
        + tx_duration
        + args.post_tx_guard_s
        + 8.0
        + args.n310_initialization_budget_s
    )
    target_5g_observations = args.num_beacons * TARGET_SSB_PER_BEACON
    bounded_5g_rx_duration = max(
        bounded_rx_duration,
        target_5g_observations / OBSERVED_VALID_SSB_PER_SECOND,
    )
    experiment_id = int(time.time_ns() // 1_000_000) & 0xFFFF
    if experiment_id == 0:
        experiment_id = 1
    plan = {
        "schema": "joint_wifi_5g_capture_plan_v2",
        "run_id": run_id,
        "testbed_id": testbed_id,
        "created_utc": utc_iso(),
        "labels": {
            "position": position,
            "condition": args.condition,
            "subject_id": args.subject_id,
            "notes": args.notes,
        },
        "num_beacons": args.num_beacons,
        "status_every_beacons": args.status_every_beacons,
        "beacon_period_ms": BEACON_PERIOD_SECONDS * 1e3,
        "nominal_tx_duration_s": tx_duration,
        "n310_initialization_budget_s": args.n310_initialization_budget_s,
        "nominal_5g_capture_blocks": int(
            round(bounded_5g_rx_duration / SSB_BLOCK_SECONDS)
        ),
        "target_valid_5g_observations": target_5g_observations,
        "observed_valid_5g_rate_used_for_planning_hz": (
            OBSERVED_VALID_SSB_PER_SECOND
        ),
        "bounded_rx_duration_s": bounded_rx_duration,
        "bounded_5g_rx_duration_s": bounded_5g_rx_duration,
        "detector_threshold": args.detector_threshold,
        "wifi_rx_gain_db": args.wifi_rx_gain,
        "wifi_tx_gain_db": args.wifi_tx_gain,
        "wifi_tx_strategy": args.wifi_tx_strategy,
        "wifi_tx_channel": args.wifi_tx_channel,
        "n310_addr": args.n310_addr,
        "experiment_id": experiment_id,
        "maximum_pair_delta_ms": args.maximum_pair_delta_ms,
        "minimum_wifi_reception_ratio": args.minimum_wifi_reception_ratio,
        "maximum_consecutive_wifi_loss": (
            args.maximum_consecutive_wifi_loss
        ),
        "topology": {
            "controller": {
                "ssh_host": "local",
                "hostname": "PC5_HOST",
            },
            "wifi_tx": {
                "ssh_host": "pc3pc4",
                "ip": "PC3PC4_HOST",
                "user": "nextnet",
                "usrp_model": "N310",
                "transport": "10GbE SFP+",
                "device_args": (
                    f"type=n3xx,addr={args.n310_addr},"
                    "master_clock_rate=122.88e6"
                ),
                "host_interface_address": "N310_HOST_ADDR",
                "usrp_serial": "CHANGE_ME_N310_SERIAL",
                "channel": args.wifi_tx_channel,
            },
            "wifi_rx": {
                "ssh_host": "pc2",
                "ip": "PC2_HOST",
                "user": "USER",
                "usrp_model": "B210",
                "usrp_serial": "CHANGE_ME_USRP_SERIAL",
            },
            "5g_rx": {
                "ssh_host": "pc1",
                "ip": "PC1_HOST",
                "user": "USER",
                "usrp_serial": "CHANGE_ME_USRP_SERIAL",
            },
        },
        "pairing_clock": {
            "field": "event_unix_ns",
            "method": "independent_host_monotonic_to_unix_anchors",
            "requires_ntp_synchronized_hosts": True,
        },
        "paths": {"run_dir": str(run_dir)},
    }
    return plan, run_dir


def run_capture(args: argparse.Namespace) -> Path:
    plan, run_dir = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return run_dir
    run_dir.mkdir(parents=True, exist_ok=False)
    rx_wifi = run_dir / "rx_wifi"
    rx_5g = run_dir / "rx_5g"
    tx_wifi = run_dir / "tx_wifi"
    fusion = run_dir / "fusion"
    clock_anchors = run_dir / "clock-anchors"
    clock_sync = run_dir / "clock-sync"
    preflight = run_dir / "preflight"
    for directory in (
        rx_wifi,
        rx_5g,
        tx_wifi,
        fusion,
        clock_anchors,
        clock_sync,
        preflight,
    ):
        directory.mkdir()
    if plan["testbed_id"]:
        testbed_source = (
            REPO_ROOT
            / "configs"
            / "testbeds"
            / f"{plan['testbed_id']}.json"
        )
        if not testbed_source.exists():
            raise RuntimeError(f"missing testbed config: {testbed_source}")
        testbed_config = json.loads(
            testbed_source.read_text(encoding="utf-8")
        )
        if testbed_config.get("testbed_id") != plan["testbed_id"]:
            raise RuntimeError(
                f"testbed config id mismatch in {testbed_source}"
            )
        testbed_copy = run_dir / "testbed-config.json"
        testbed_copy.write_text(
            json.dumps(testbed_config, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        plan["testbed_config"] = {
            "source": str(testbed_source),
            "run_copy": str(testbed_copy),
            "sha256": sha256(testbed_copy),
        }
    remote_run = remote_path(run_dir, args.storage_root)
    wifi_config = run_dir / "wifi-effective-config.json"
    write_wifi_config(
        wifi_config,
        remote_run / "rx_wifi",
        args.detector_threshold,
        plan["experiment_id"],
        args.wifi_rx_gain,
    )
    plan["wifi_effective_config_sha256"] = sha256(wifi_config)
    wifi_anchor_command = [
        "ssh",
        "pc2",
        "env",
        f"PYTHONPATH={PC2_PYTHONPATH}",
        str(PC2_PYTHON),
        "-m",
        "src.python.fusion_dataset.capture_clock_anchor",
        "--output",
        str(remote_run / "clock-anchors" / "wifi-rx.json"),
    ]
    nr_anchor_command = [
        "ssh",
        "pc1",
        "env",
        f"PYTHONPATH={PC1_PYTHONPATH}",
        str(PC1_UHD_PYTHON),
        "-m",
        "src.python.fusion_dataset.capture_clock_anchor",
        "--output",
        str(remote_run / "clock-anchors" / "5g-rx.json"),
    ]
    ssb_command = [
        "ssh",
        "pc1",
        "env",
        f"PYTHONPATH={PC1_PYTHONPATH}",
        str(PC1_UHD_PYTHON),
        "-u",
        "-m",
        "src.python.fusion_dataset.online_5g_hssb_jsonl_parallel",
        "--serial",
        "CHANGE_ME_USRP_SERIAL",
        "--freq",
        "3541.44e6",
        "--rate",
        "15.36e6",
        "--gain",
        "60",
        "--duration-ms",
        "20",
        "--warmup-iters",
        "5",
        "--channel",
        "0",
        "--force-nid2",
        str(args.force_nid2),
        "--enable-cfo-correction",
        "--cfo-warmup-iters",
        "30",
        "--cfo-correction-sign",
        "-1",
        "--duration-s",
        str(plan["bounded_5g_rx_duration_s"]),
        "--clock-anchor",
        str(remote_run / "clock-anchors" / "5g-rx.json"),
        "--output-jsonl",
        str(remote_run / "rx_5g" / "hssb.jsonl"),
        "--output-rxgrid-cf32",
        str(remote_run / "rx_5g" / "rxgrid.cf32"),
        "--output-hssb-cf32",
        str(remote_run / "rx_5g" / "hssb.cf32"),
        "--processing-workers",
        "2",
        "--truncate-output",
    ]
    if args.force_ncellid is not None:
        ssb_command.extend(["--force-ncellid", str(args.force_ncellid)])
    if args.force_ibar_ssb is not None:
        ssb_command.extend(["--force-ibar-ssb", str(args.force_ibar_ssb)])
    helper = PC2_REPO / "tests/bf_like/campaign/run_receiver_for_duration.py"
    wifi_rx_command = [
        "ssh",
        "pc2",
        "/usr/bin/python3",
        "-u",
        str(helper),
        "--binary",
        str(PC2_REPO / "build/cpp/online_waveform_pipeline"),
        "--config",
        str(remote_run / "wifi-effective-config.json"),
        "--cwd",
        str(PC2_REPO),
        "--duration-s",
        str(plan["bounded_rx_duration_s"]),
    ]
    tx_command = [
        "ssh",
        "pc3pc4",
        "env",
        f"PYTHONPATH={PC3_PYTHONPATH}",
        str(PC3_UHD_PYTHON),
        "-u",
        "-m",
        "src.python.wifi_sensing.tx_wifi_usrp",
        "--mode",
        "beacon",
        "--device-args",
        f"type=n3xx,addr={args.n310_addr},master_clock_rate=122.88e6",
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
        str(args.wifi_tx_gain),
        "--channel",
        str(args.wifi_tx_channel),
        "--amplitude",
        str(args.wifi_tx_amplitude),
        "--wifi-channel",
        "11",
        "--ssid",
        "USRP_CHANNEL11",
        "--bssid",
        "02:11:22:33:44:55",
        "--beacon-interval-tu",
        "100",
        "--num-packets",
        str(args.num_beacons),
        "--experiment-id",
        str(plan["experiment_id"]),
        "--transmitter-id",
        "1",
        "--tx-strategy",
        args.wifi_tx_strategy,
        "--stream-batch-packets",
        str(args.wifi_stream_batch_packets),
        "--start-delay-sec",
        str(args.tx_start_delay_s),
        "--progress-every",
        str(args.status_every_beacons),
        "--save-first-npz",
        str(remote_run / "tx_wifi" / "first-packet.npz"),
        "--local-json",
        str(remote_run / "tx_wifi" / "state.json"),
    ]
    ntp_commands = {
        "wifi_rx": [
            "ssh",
            "pc2",
            "timedatectl",
            "show",
            "-p",
            "NTPSynchronized",
            "--value",
        ],
        "5g_rx": [
            "ssh",
            "pc1",
            "timedatectl",
            "show",
            "-p",
            "NTPSynchronized",
            "--value",
        ],
    }
    wifi_tx_preflight_command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "pc3pc4",
        "uhd_find_devices",
        "--args",
        f"type=n3xx,addr={args.n310_addr}",
    ]
    wifi_rx_preflight_command = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=8",
        "pc2",
        (
            f"test -x {PC2_REPO / 'build/cpp/online_waveform_pipeline'} "
            f"&& test -f {helper} "
            f"&& strings {PC2_REPO / 'build/cpp/online_waveform_pipeline'} "
            "| grep -q wifi_frame_timing_v1 "
            "&& uhd_find_devices --args serial=CHANGE_ME_USRP_SERIAL"
        ),
    ]
    plan["commands"] = {
        "preflight_wifi_tx": wifi_tx_preflight_command,
        "preflight_wifi_rx": wifi_rx_preflight_command,
        "ntp_checks": ntp_commands,
        "clock_anchor_wifi_rx": wifi_anchor_command,
        "clock_anchor_5g_rx": nr_anchor_command,
        "rx_5g": ssb_command,
        "rx_wifi": wifi_rx_command,
        "tx_wifi": tx_command,
    }
    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    wifi_tx_preflight = subprocess.run(
        wifi_tx_preflight_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    (preflight / "wifi_tx.log").write_text(
        wifi_tx_preflight.stdout,
        encoding="utf-8",
    )
    if (
        wifi_tx_preflight.returncode != 0
        or "N310" not in wifi_tx_preflight.stdout.upper()
    ):
        raise RuntimeError(
            "WiFi TX preflight failed: Spark cannot reach PC3 or UHD did "
            f"not discover the N310 at {args.n310_addr}; see "
            f"{preflight / 'wifi_tx.log'}"
        )
    print(
        f"CAPTURE_PREFLIGHT | wifi_tx=reachable | usrp=N310 "
        f"| addr={args.n310_addr}",
        flush=True,
    )
    wifi_rx_preflight = subprocess.run(
        wifi_rx_preflight_command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    (preflight / "wifi_rx.log").write_text(
        wifi_rx_preflight.stdout,
        encoding="utf-8",
    )
    if (
        wifi_rx_preflight.returncode != 0
        or "CHANGE_ME_USRP_SERIAL" not in wifi_rx_preflight.stdout
    ):
        raise RuntimeError(
            "WiFi RX preflight failed: Spark cannot reach Pablosito, the "
            "receiver binary/helper is missing, or B210 CHANGE_ME_USRP_SERIAL is "
            f"unavailable; see {preflight / 'wifi_rx.log'}"
        )
    print(
        "CAPTURE_PREFLIGHT | wifi_rx=reachable | usrp=B210 "
        "| serial=CHANGE_ME_USRP_SERIAL",
        flush=True,
    )
    ntp_results = {}
    for role, command in ntp_commands.items():
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        ntp_results[role] = result
        (clock_sync / f"{role}.log").write_text(
            result.stdout,
            encoding="utf-8",
        )
        if result.returncode != 0 or result.stdout.strip().lower() != "yes":
            raise RuntimeError(
                f"{role} is not NTP synchronized: "
                f"code={result.returncode}, output={result.stdout!r}"
            )
    anchor_results = {}
    for role, command in (
        ("wifi_rx", wifi_anchor_command),
        ("5g_rx", nr_anchor_command),
    ):
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        anchor_results[role] = result
        (clock_anchors / f"{role}.log").write_text(
            result.stdout,
            encoding="utf-8",
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"{role} clock anchor failed with code {result.returncode}"
            )
    ssb_log_path = rx_5g / "process.log"
    wifi_log_path = rx_wifi / "process.log"
    started_ns = time.time_ns()
    with (
        ssb_log_path.open("w", encoding="utf-8") as ssb_log,
        wifi_log_path.open("w", encoding="utf-8") as wifi_log,
    ):
        print(
            f"CAPTURE_SETUP | run_id={plan['run_id']} "
            f"| position={plan['labels']['position']} "
            f"| requested_beacons={args.num_beacons}",
            flush=True,
        )
        ssb_process = subprocess.Popen(
            ssb_command,
            stdout=ssb_log,
            stderr=subprocess.STDOUT,
        )
        wifi_process = None
        tx_process = None
        try:
            wait_for_text(
                ssb_process,
                ssb_log_path,
                "READY | joint_5g_hssb",
                90.0,
            )
            print("CAPTURE_READY | receiver=5g | host=pc1", flush=True)
            wifi_process = subprocess.Popen(
                wifi_rx_command,
                stdout=wifi_log,
                stderr=subprocess.STDOUT,
            )
            wait_for_text(
                wifi_process,
                wifi_log_path,
                "STATUS | rate=",
                30.0,
            )
            print("CAPTURE_READY | receiver=wifi | host=pc2", flush=True)
            print(
                f"CAPTURE_GUARD | pre_tx_seconds={args.pre_tx_guard_s}",
                flush=True,
            )
            time.sleep(args.pre_tx_guard_s)
            with (tx_wifi / "process.log").open(
                "w",
                encoding="utf-8",
            ) as tx_log:
                tx_process = subprocess.Popen(
                    tx_command,
                    stdout=tx_log,
                    stderr=subprocess.STDOUT,
                )
                next_progress = args.status_every_beacons
                last_sent = 0
                tx_state_path = tx_wifi / "state.json"
                while tx_process.poll() is None:
                    state = read_json_if_available(tx_state_path)
                    last_sent = int(state.get("sent_packets", last_sent) or 0)
                    if last_sent >= next_progress:
                        print_capture_progress(
                            sent_beacons=last_sent,
                            requested_beacons=args.num_beacons,
                            wifi_features=rx_wifi / "features.jsonl",
                            ssb_features=rx_5g / "hssb.jsonl",
                            wifi_process=wifi_process,
                            ssb_process=ssb_process,
                        )
                        while next_progress <= last_sent:
                            next_progress += args.status_every_beacons
                    if wifi_process.poll() is not None:
                        raise RuntimeError(
                            "WiFi receiver stopped while TX was active; "
                            f"code={wifi_process.returncode}"
                        )
                    if ssb_process.poll() is not None:
                        raise RuntimeError(
                            "5G receiver stopped while TX was active; "
                            f"code={ssb_process.returncode}"
                        )
                    time.sleep(0.25)
                tx_code = tx_process.wait()
                final_state = read_json_if_available(tx_state_path)
                last_sent = int(
                    final_state.get("sent_packets", last_sent) or 0
                )
                print_capture_progress(
                    sent_beacons=last_sent,
                    requested_beacons=args.num_beacons,
                    wifi_features=rx_wifi / "features.jsonl",
                    ssb_features=rx_5g / "hssb.jsonl",
                    wifi_process=wifi_process,
                    ssb_process=ssb_process,
                    phase="TX_COMPLETE" if tx_code == 0 else "TX_FAILED",
                )
                if tx_code != 0:
                    tx_tail = (tx_wifi / "process.log").read_text(
                        encoding="utf-8",
                        errors="replace",
                    )[-1000:]
                    raise RuntimeError(
                        f"WiFi TX exited with code {tx_code}: {tx_tail}"
                    )
            time.sleep(args.post_tx_guard_s)
            wifi_code = wifi_process.wait(timeout=60.0)
            next_drain_report = time.monotonic()
            drain_deadline = (
                time.monotonic() + plan["bounded_5g_rx_duration_s"] + 30.0
            )
            while ssb_process.poll() is None:
                if time.monotonic() >= next_drain_report:
                    print_capture_progress(
                        sent_beacons=last_sent,
                        requested_beacons=args.num_beacons,
                        wifi_features=rx_wifi / "features.jsonl",
                        ssb_features=rx_5g / "hssb.jsonl",
                        wifi_process=wifi_process,
                        ssb_process=ssb_process,
                        phase="5G_DRAIN",
                    )
                    next_drain_report = time.monotonic() + 5.0
                if time.monotonic() > drain_deadline:
                    raise RuntimeError("5G receiver exceeded its deadline")
                time.sleep(0.25)
            ssb_code = ssb_process.wait()
        except Exception:
            for process in (tx_process, wifi_process, ssb_process):
                if process is not None and process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
            raise
    finished_ns = time.time_ns()
    plan.update(
        {
            "started_unix_ns": started_ns,
            "finished_unix_ns": finished_ns,
            "duration_s": (finished_ns - started_ns) / 1e9,
            "exit_codes": {
                "preflight_wifi_tx": wifi_tx_preflight.returncode,
                "preflight_wifi_rx": wifi_rx_preflight.returncode,
                "ntp_wifi_rx": ntp_results["wifi_rx"].returncode,
                "ntp_5g_rx": ntp_results["5g_rx"].returncode,
                "clock_anchor_wifi_rx": anchor_results[
                    "wifi_rx"
                ].returncode,
                "clock_anchor_5g_rx": anchor_results["5g_rx"].returncode,
                "rx_5g": ssb_code,
                "rx_wifi": wifi_code,
                "tx_wifi": tx_code,
            },
        }
    )
    manifest_path.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if any(code != 0 for code in plan["exit_codes"].values()):
        raise RuntimeError(f"capture process failed: {plan['exit_codes']}")
    for optional_empty_output in (
        rx_wifi / "features.jsonl",
        rx_wifi / "csi.cf32",
        rx_wifi / "frame-timings.jsonl",
        rx_wifi / "block-timings.jsonl",
    ):
        optional_empty_output.touch(exist_ok=True)
    wait_nfs_stable(
        [
            rx_wifi / "features.jsonl",
            rx_wifi / "frame-timings.jsonl",
            rx_5g / "hssb.jsonl",
        ]
    )
    summary = postprocess_run(
        run_dir,
        maximum_delta_ms=args.maximum_pair_delta_ms,
    )
    wifi_timing_summary = summary["wifi_timestamp_normalization"]
    if (
        wifi_timing_summary["feature_rows"]
        != wifi_timing_summary["normalized_rows"]
        or wifi_timing_summary["features_without_timing"] != 0
        or wifi_timing_summary["unused_timing_rows"] != 0
    ):
        raise RuntimeError(
            "WiFi timing closure failed: "
            f"{wifi_timing_summary}"
        )
    plan["counts"] = {
        "wifi_rows": line_count(rx_wifi / "features.jsonl"),
        "ssb_rows": line_count(rx_5g / "hssb.jsonl"),
        "paired_rows": summary["pairing"]["matched_pairs"],
    }
    plan["postprocess"] = summary
    tx_state = read_json_if_available(tx_wifi / "state.json")
    async_event_counts = tx_state.get("async_event_counts", {})
    fatal_async_events = {
        name: int(count)
        for name, count in async_event_counts.items()
        if "burst_ack" not in name and int(count) > 0
    }
    plan["wifi_tx_integrity"] = {
        "strategy": tx_state.get("tx_strategy"),
        "sent_packets": int(tx_state.get("sent_packets", 0) or 0),
        "zero_sends": int(tx_state.get("total_zero_sends", 0) or 0),
        "async_event_counts": async_event_counts,
        "fatal_async_events": fatal_async_events,
    }
    plan["wifi_reception_quality"] = wifi_counter_quality(
        rx_wifi / "features.jsonl",
        args.num_beacons,
    )
    manifest_path.write_text(
        json.dumps(plan, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if fatal_async_events:
        raise RuntimeError(
            "N310 TX integrity failed: "
            f"{fatal_async_events}"
        )
    if (
        plan["wifi_tx_integrity"]["sent_packets"]
        != args.num_beacons
        or plan["wifi_tx_integrity"]["zero_sends"] != 0
    ):
        raise RuntimeError(
            "N310 TX packet/zero-send closure failed: "
            f"{plan['wifi_tx_integrity']}"
        )
    wifi_quality = plan["wifi_reception_quality"]
    if wifi_quality["reception_ratio"] < args.minimum_wifi_reception_ratio:
        raise RuntimeError(
            "WiFi reception below acceptance threshold: "
            f"{wifi_quality['reception_ratio']:.3%} < "
            f"{args.minimum_wifi_reception_ratio:.3%}"
        )
    if (
        wifi_quality["maximum_consecutive_loss"]
        > args.maximum_consecutive_wifi_loss
    ):
        raise RuntimeError(
            "WiFi consecutive-loss limit exceeded: "
            f"{wifi_quality['maximum_consecutive_loss']} > "
            f"{args.maximum_consecutive_wifi_loss}"
        )
    return run_dir


def main() -> int:
    args = arguments()
    if args.dry_run:
        run_dir = run_capture(args)
        print(run_dir)
        return 0
    lock_path = args.storage_root / "campaigns" / ".wifi_hardware_campaign.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Another WiFi/BF hardware campaign holds the global lock")
        lock.seek(0)
        lock.truncate()
        lock.write(f"joint-wifi-5g pid={os.getpid()}\n")
        lock.flush()
        run_dir = run_capture(args)
    print(run_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
