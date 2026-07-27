#!/usr/bin/env python3
"""Run one bounded 10 ms BF Doppler capture from Spark."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]
LOCAL_STORAGE = Path("/srv/sync-experiments")
REMOTE_STORAGE = Path("/mnt/sync-experiments")
PC2_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
PC3_REPO = Path("/home/USER/syncSense/modulos_rx_tx")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def motion_interval(value: str) -> tuple[float, float]:
    try:
        start, end = (float(part) for part in value.split(":", maxsplit=1))
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(
            "--motion-interval must be START:END seconds"
        ) from error
    if not 0.0 <= start < end:
        raise argparse.ArgumentTypeError(
            "--motion-interval must satisfy 0 <= START < END"
        )
    return start, end


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--purpose", choices=("empty-calibration", "motion-check"),
        default="empty-calibration",
    )
    parser.add_argument("--duration-s", type=float, default=30.0)
    parser.add_argument("--period-ms", type=float, default=10.0)
    parser.add_argument("--detector-threshold", type=float, default=0.70)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--capture-id")
    parser.add_argument(
        "--motion-interval",
        type=motion_interval,
        action="append",
        default=[],
        help="Known movement interval START:END seconds; repeatable.",
    )
    parser.add_argument("--storage-root", type=Path, default=LOCAL_STORAGE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.duration_s < 10:
        parser.error("--duration-s must be at least 10 seconds")
    if args.period_ms <= 0:
        parser.error("--period-ms must be positive")
    if not 0 <= args.detector_threshold <= 1:
        parser.error("--detector-threshold must be between 0 and 1")
    if args.purpose == "motion-check" and args.calibration is None:
        parser.error("motion-check requires --calibration")
    return args


def remote_path(local: Path, storage_root: Path) -> Path:
    return REMOTE_STORAGE / local.relative_to(storage_root)


def receiver_visible_path(path: Path, storage_root: Path) -> Path:
    """Map Spark storage paths to the same NFS tree as seen from PC3."""
    try:
        return remote_path(path, storage_root)
    except ValueError:
        if path == REMOTE_STORAGE or REMOTE_STORAGE in path.parents:
            return path
        raise ValueError(
            f"{path} must be inside {storage_root} or {REMOTE_STORAGE}"
        )


def tee_lines(stream, log) -> None:
    """Mirror compact remote Doppler output to the Spark terminal and log."""
    for line in stream:
        log.write(line)
        log.flush()
        print(line, end="", flush=True)


def write_effective_config(
    path: Path,
    remote_capture: Path,
    threshold: float,
    experiment_id: int,
) -> None:
    source = REPO_ROOT / "configs/pipelines/bf_like_golay52_doppler_online.json"
    config = json.loads(source.read_text(encoding="utf-8"))
    config["waveform_config"]["detector"]["metric_threshold"] = threshold
    config["waveform_config"]["filters"]["experiment_id"] = experiment_id
    output = config["output"]
    output.update(
        {
            "feature_path": str(remote_capture / "features.jsonl"),
            "csi_raw_path": str(remote_capture / "csi.cf32"),
            "frame_timing_path": str(remote_capture / "frame-timings.jsonl"),
            "block_timing_path": str(remote_capture / "block-timings.jsonl"),
        }
    )
    path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def wait_ready(process: subprocess.Popen, log_path: Path, timeout_s: float = 30) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"receiver exited before readiness: {process.returncode}")
        if log_path.exists() and "STATUS | rate=" in log_path.read_text(
            encoding="utf-8", errors="replace"
        ):
            return
        time.sleep(0.25)
    raise RuntimeError("receiver did not become ready in 30 seconds")


def run(args: argparse.Namespace) -> Path:
    capture_id = args.capture_id or f"bf-doppler-{args.purpose}-{utc_stamp()}"
    capture_dir = args.storage_root / "bf-doppler-captures" / capture_id
    remote_capture = remote_path(capture_dir, args.storage_root)
    experiment_id = int(time.time())
    num_packets = int(round(args.duration_s * 1000.0 / args.period_ms))
    if args.dry_run:
        print(json.dumps({
            "capture_id": capture_id,
            "purpose": args.purpose,
            "period_ms": args.period_ms,
            "duration_s": args.duration_s,
            "num_packets": num_packets,
        }, indent=2))
        return capture_dir

    capture_dir.mkdir(parents=True, exist_ok=False)
    effective = capture_dir / "effective-config.json"
    write_effective_config(
        effective, remote_capture, args.detector_threshold, experiment_id
    )
    rx_log_path = capture_dir / "receiver.log"
    tx_log_path = capture_dir / "transmitter.log"
    rx_helper = PC3_REPO / "tests/bf_like/campaign/run_receiver_for_duration.py"
    rx_command = [
        "ssh", "pc3pc4", "/usr/bin/python3", "-u", str(rx_helper),
        "--binary", str(PC3_REPO / "build/cpp/online_waveform_pipeline"),
        "--config", str(remote_capture / "effective-config.json"),
        "--cwd", str(PC3_REPO),
        "--duration-s", str(args.duration_s + 8.0),
    ]
    tx_command = [
        "ssh", "pc2", "env", f"PYTHONPATH={PC2_REPO}", "/usr/bin/python3", "-u",
        "-m", "src.python.bf_sensing.tx_bf_doppler_usrp",
        "--serial", "CHANGE_ME_USRP_SERIAL", "--freq", "2.462e9", "--rate", "20e6",
        "--bandwidth", "20e6", "--gain", "76", "--amplitude", "0.68",
        "--period-ms", str(args.period_ms), "--duration-s", str(args.duration_s),
        "--num-packets", str(num_packets), "--experiment-id", str(experiment_id),
        "--session-id", "1", "--transmitter-id", "1", "--receiver-group-id", "0",
    ]
    manifest = {
        "schema": "bf_doppler_capture_v1",
        "capture_id": capture_id,
        "purpose": args.purpose,
        "experiment_id": experiment_id,
        "period_ms": args.period_ms,
        "duration_s": args.duration_s,
        "num_packets": num_packets,
        "detector_threshold": args.detector_threshold,
        "motion_intervals_s": [list(value) for value in args.motion_interval],
        "effective_config_sha256": sha256(effective),
        "rx_command": rx_command,
        "tx_command": tx_command,
        "started_unix_ns": time.time_ns(),
    }
    manifest_path = capture_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    online_analyzer = None
    online_log = None
    online_tee = None
    with rx_log_path.open("w", encoding="utf-8") as rx_log:
        receiver = subprocess.Popen(rx_command, stdout=rx_log, stderr=subprocess.STDOUT)
        try:
            wait_ready(receiver, rx_log_path)
            if args.purpose == "motion-check":
                remote_calibration = receiver_visible_path(
                    args.calibration, args.storage_root
                )
                online_command = [
                    "ssh", "pc3pc4", "env", f"PYTHONPATH={PC3_REPO}",
                    "/usr/bin/python3", "-u",
                    "-m", "src.python.bf_sensing.bf_doppler_online",
                    "--input", str(remote_capture / "features.jsonl"),
                    "--calibration", str(remote_calibration),
                    "--output-decisions", str(remote_capture / "motion-decisions.jsonl"),
                    "--output-spectrogram",
                    str(remote_capture / "doppler-spectrogram.jsonl"),
                    "--period-ms", str(args.period_ms),
                    "--stop-when-idle-s", "3.0",
                    "--duration-s", str(args.duration_s + 20.0),
                    "--decision-metric", "amplitude_shape_energy_db",
                    "--display", "compact",
                    "--spectrum-every", "4",
                    "--truncate-output",
                ]
                online_log = (capture_dir / "online-analysis.log").open(
                    "w", encoding="utf-8"
                )
                online_analyzer = subprocess.Popen(
                    online_command,
                    cwd=REPO_ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                if online_analyzer.stdout is None:
                    raise RuntimeError("failed to capture live Doppler output")
                online_tee = threading.Thread(
                    target=tee_lines,
                    args=(online_analyzer.stdout, online_log),
                    daemon=True,
                )
                online_tee.start()
                manifest["online_analysis_command"] = online_command
            with tx_log_path.open("w", encoding="utf-8") as tx_log:
                tx_result = subprocess.run(
                    tx_command, stdout=tx_log, stderr=subprocess.STDOUT, check=False
                )
            try:
                # Let the bounded helper stop the C++ receiver itself.  Sending
                # SIGINT to the outer ssh process makes ssh return 255 even
                # when the remote receiver closed normally.
                rx_code = receiver.wait(timeout=15)
            except subprocess.TimeoutExpired:
                receiver.terminate()
                receiver.wait(timeout=10)
                raise RuntimeError("receiver helper exceeded its bounded duration")
            if online_analyzer is not None:
                try:
                    online_code = online_analyzer.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    online_analyzer.terminate()
                    online_code = online_analyzer.wait(timeout=5)
                if online_tee is not None:
                    online_tee.join(timeout=5)
                manifest["online_analysis_exit_code"] = online_code
        except Exception:
            receiver.terminate()
            receiver.wait(timeout=10)
            if online_analyzer is not None and online_analyzer.poll() is None:
                online_analyzer.terminate()
                online_analyzer.wait(timeout=5)
            if online_tee is not None:
                online_tee.join(timeout=5)
            raise
        finally:
            if online_log is not None:
                online_log.close()

    features = capture_dir / "features.jsonl"
    received = 0
    # The three machines access the capture through NFS.  Wait until the
    # Spark-side view has stopped changing before validating or analysing it.
    stable_checks = 0
    previous_size = -1
    for _ in range(40):
        current_size = features.stat().st_size if features.exists() else 0
        if current_size > 0 and current_size == previous_size:
            stable_checks += 1
            if stable_checks >= 3:
                break
        else:
            stable_checks = 0
        previous_size = current_size
        time.sleep(0.25)
    if features.exists():
        with features.open("r", encoding="utf-8") as source:
            received = sum(1 for line in source if line.strip())
    manifest.update(
        {
            "finished_unix_ns": time.time_ns(),
            "tx_exit_code": tx_result.returncode,
            "rx_exit_code": rx_code,
            "received_feature_rows": received,
            "reception_percent": 100.0 * received / num_packets,
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if tx_result.returncode != 0 or rx_code != 0:
        raise RuntimeError(f"hardware capture failed: tx={tx_result.returncode}, rx={rx_code}")

    offline = [
        sys.executable, "-m", "src.python.bf_sensing.bf_doppler_offline"
    ]
    decisions = capture_dir / "motion-decisions.jsonl"
    if args.purpose == "empty-calibration":
        calibration = capture_dir / "empty-calibration.json"
        command = offline + [
            "calibrate-empty", "--input", str(features),
            "--output-calibration", str(calibration),
            "--output-decisions", str(decisions),
            "--calibration-id", capture_id,
            "--period-ms", str(args.period_ms),
        ]
        with (capture_dir / "analysis.log").open("w", encoding="utf-8") as log:
            analysis = subprocess.run(
                command, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False
            )
        manifest["analysis_exit_code"] = analysis.returncode
        manifest["analysis_command"] = command
    else:
        analysis_code = int(manifest.get("online_analysis_exit_code", -1))
        if decisions.exists():
            with decisions.open("r", encoding="utf-8") as source:
                live_decision_rows = sum(1 for line in source if line.strip())
        else:
            live_decision_rows = 0
        manifest["live_decision_rows"] = live_decision_rows
        spectrogram = capture_dir / "doppler-spectrogram.jsonl"
        if spectrogram.exists():
            with spectrogram.open("r", encoding="utf-8") as source:
                spectrogram_rows = sum(1 for line in source if line.strip())
        else:
            spectrogram_rows = 0
        manifest["live_spectrogram_rows"] = spectrogram_rows
        if analysis_code == 0 and live_decision_rows < 2:
            analysis_code = 3
            manifest["online_analysis_validation_error"] = (
                "fewer than two live Doppler decisions were produced"
            )
        if analysis_code == 0 and spectrogram_rows != live_decision_rows:
            analysis_code = 4
            manifest["online_spectrogram_validation_error"] = (
                "spectrogram row count does not match live decision row count"
            )
        plot_command = [
            sys.executable,
            "-m",
            "src.python.bf_sensing.plot_time_doppler",
            "--input",
            str(spectrogram),
            "--output",
            str(capture_dir / "doppler-spectrogram.png"),
        ]
        for start, end in args.motion_interval:
            plot_command.extend(["--motion-interval", f"{start}:{end}"])
        with (capture_dir / "doppler-plot.log").open("w", encoding="utf-8") as log:
            plot_result = subprocess.run(
                plot_command,
                cwd=REPO_ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        manifest["doppler_plot_command"] = plot_command
        manifest["doppler_plot_exit_code"] = plot_result.returncode
        manifest["analysis_exit_code"] = analysis_code
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if manifest["analysis_exit_code"] != 0:
        raise RuntimeError(
            f"Doppler analysis failed with code {manifest['analysis_exit_code']}"
        )
    return capture_dir


def main() -> int:
    args = arguments()
    if args.dry_run:
        capture_dir = run(args)
        print(capture_dir)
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
        lock.write(f"bf-doppler pid={os.getpid()}\n")
        lock.flush()
        capture_dir = run(args)
    print(capture_dir)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
