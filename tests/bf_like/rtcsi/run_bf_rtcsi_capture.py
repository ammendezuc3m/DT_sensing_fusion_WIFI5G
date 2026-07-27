#!/usr/bin/env python3
"""Run the isolated C++ BF-like round-trip CSI/Doppler experiment from Spark."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


LOCAL_STORAGE = Path("/srv/sync-experiments")
REMOTE_STORAGE = Path("/mnt/sync-experiments")
PC2_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
PC3_REPO = Path("/home/USER/syncSense/modulos_rx_tx")
CPP_RELATIVE = Path("tests/bf_like/rtcsi_cpp/build/alb_bf_rtcsi_tdd")
LOCK_PATH = Path("/tmp/alb-bf-rtcsi-hardware.lock")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--purpose",
        choices=("empty-calibration", "motion-check"),
        required=True,
    )
    parser.add_argument("--duration-s", type=float, default=30.0)
    parser.add_argument("--round-period-ms", type=float, default=20.0)
    parser.add_argument("--response-delay-ms", type=float, default=15.0)
    parser.add_argument("--tx-gain", type=float, default=76.0)
    parser.add_argument("--pc2-rx-gain", type=float, default=35.0)
    parser.add_argument("--pc3-rx-gain", type=float, default=60.0)
    parser.add_argument("--amplitude", type=float, default=0.68)
    parser.add_argument("--detector-threshold", type=float, default=0.65)
    parser.add_argument("--decode-metric", type=float, default=0.25)
    parser.add_argument("--maximum-round-code-error", type=float, default=0.40)
    parser.add_argument("--minimum-received-fraction", type=float, default=0.55)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--capture-id")
    parser.add_argument("--storage-root", type=Path, default=LOCAL_STORAGE)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.duration_s < 10:
        parser.error("--duration-s must be at least 10")
    if args.purpose == "motion-check" and args.calibration is None:
        parser.error("motion-check requires --calibration")
    if args.response_delay_ms + 1 >= args.round_period_ms:
        parser.error("response delay must leave at least 1 ms in each round")
    if not 0.0 < args.minimum_received_fraction <= 1.0:
        parser.error("--minimum-received-fraction must lie in (0, 1]")
    return args


def remote_path(local: Path, storage_root: Path) -> Path:
    return REMOTE_STORAGE / local.relative_to(storage_root)


def pc2_python(module: str, *arguments_: str) -> list[str]:
    return [
        "ssh",
        "pc2",
        f"cd {PC2_REPO} && PYTHONPATH=. python3 -m {module} "
        + " ".join(arguments_),
    ]


def wait_for_text(
    process: subprocess.Popen, log_path: Path, text: str, timeout_s: float
) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"remote process exited before readiness: {process.returncode}"
            )
        if log_path.exists() and text in log_path.read_text(
            encoding="utf-8", errors="replace"
        ):
            return
        time.sleep(0.2)
    raise RuntimeError(f"did not observe {text!r} within {timeout_s}s")


def run_logged(command: list[str], log_path: Path) -> int:
    with log_path.open("w", encoding="utf-8") as log:
        return subprocess.run(
            command, stdout=log, stderr=subprocess.STDOUT, check=False
        ).returncode


def run(args: argparse.Namespace) -> Path:
    capture_id = args.capture_id or f"bf-rtcsi-{args.purpose}-{utc_stamp()}"
    capture_dir = args.storage_root / "bf-rtcsi-captures" / capture_id
    remote_dir = remote_path(capture_dir, args.storage_root)
    rounds = int(round(args.duration_s * 1000.0 / args.round_period_ms))
    experiment_id = int(time.time())
    shared_start_unix_ns = None
    bank = remote_dir / "bank.cf32"
    bank_metadata = remote_dir / "bank.json"
    arm_file = Path(f"/tmp/alb-bf-rtcsi-{experiment_id}.arm")
    responder = [
        "ssh",
        "pc3pc4",
        (
            f"cd {PC3_REPO} && {CPP_RELATIVE} responder "
            f"--serial CHANGE_ME_USRP_SERIAL --bank {bank} --rounds {rounds} "
            f"--period-ms {args.round_period_ms} "
            f"--response-delay-ms {args.response_delay_ms} "
            f"--freq 2.462e9 --rate 20e6 "
            f"--rx-gain {args.pc3_rx_gain} --tx-gain {args.tx_gain} "
            f"--detector-threshold {args.detector_threshold} "
            f"--arm-file {arm_file} "
            f"--output-prefix {remote_dir / 'forward'}"
        ),
    ]
    initiator = [
        "ssh",
        "pc2",
        (
            f"cd {PC2_REPO} && {CPP_RELATIVE} initiator "
            f"--serial CHANGE_ME_USRP_SERIAL --bank {bank} --rounds {rounds} "
            f"--period-ms {args.round_period_ms} "
            f"--response-delay-ms {args.response_delay_ms} "
            f"--freq 2.462e9 --rate 20e6 "
            f"--rx-gain {args.pc2_rx_gain} --tx-gain {args.tx_gain} "
            f"--detector-threshold {args.detector_threshold} "
            f"--arm-file {arm_file} "
            f"--output-prefix {remote_dir / 'reverse'}"
        ),
    ]
    bank_command = pc2_python(
        "src.python.bf_sensing.rtcsi_waveform_bank",
        "--output", str(bank),
        "--metadata", str(bank_metadata),
        "--num-rounds", str(rounds),
        "--experiment-id", str(experiment_id),
        "--freq", "2.462e9",
        "--rate", "20e6",
        "--tx-gain", str(args.tx_gain),
        "--amplitude", str(args.amplitude),
    )
    plan = {
        "schema": "alb_bf_rtcsi_cpp_capture_v2",
        "capture_id": capture_id,
        "purpose": args.purpose,
        "duration_s": args.duration_s,
        "round_period_ms": args.round_period_ms,
        "response_delay_ms": args.response_delay_ms,
        "expected_rounds": rounds,
        "experiment_id": experiment_id,
        "shared_start_unix_ns": shared_start_unix_ns,
        "bank_command": bank_command,
        "responder_command": responder,
        "initiator_command": initiator,
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return capture_dir

    capture_dir.mkdir(parents=True, exist_ok=False)
    os.chmod(capture_dir, 0o777)
    manifest_path = capture_dir / "manifest.json"
    manifest_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    with LOCK_PATH.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another BF/WiFi hardware run is active") from error
        bank_code = run_logged(bank_command, capture_dir / "bank.log")
        if bank_code:
            raise RuntimeError(f"waveform bank generation failed: {bank_code}")
        with (
            (capture_dir / "initiator.log").open("w", encoding="utf-8")
        ) as initiator_log, (
            (capture_dir / "responder.log").open("w", encoding="utf-8")
        ) as responder_log:
            initiator_process = subprocess.Popen(
                initiator, stdout=initiator_log, stderr=subprocess.STDOUT
            )
            responder_process = subprocess.Popen(
                responder,
                stdout=responder_log,
                stderr=subprocess.STDOUT,
            )
            try:
                wait_for_text(
                    initiator_process,
                    capture_dir / "initiator.log",
                    "READY initiator_cpp",
                    90.0,
                )
                wait_for_text(
                    responder_process,
                    capture_dir / "responder.log",
                    "READY responder_cpp",
                    90.0,
                )
                shared_start_unix_ns = time.time_ns() + 3_000_000_000
                plan["shared_start_unix_ns"] = shared_start_unix_ns
                manifest_path.write_text(
                    json.dumps(plan, indent=2) + "\n", encoding="utf-8"
                )
                arm_processes = [
                    subprocess.Popen(
                        [
                            "ssh",
                            host,
                            (
                                f"printf '%s\\n' {shared_start_unix_ns} "
                                f"> {arm_file}"
                            ),
                        ]
                    )
                    for host in ("pc2", "pc3pc4")
                ]
                if any(process.wait(timeout=5.0) for process in arm_processes):
                    raise RuntimeError("failed to arm one or both radio hosts")
                initiator_code = initiator_process.wait(
                    timeout=args.duration_s + 30.0
                )
                responder_code = responder_process.wait(timeout=30.0)
            except Exception:
                initiator_process.terminate()
                initiator_process.wait(timeout=10.0)
                if responder_process is not None:
                    responder_process.terminate()
                    responder_process.wait(timeout=10.0)
                raise
    if initiator_code or responder_code:
        raise RuntimeError(
            f"RTCSI RF capture failed: initiator={initiator_code}, "
            f"responder={responder_code}"
        )

    decode_forward = pc2_python(
        "src.python.bf_sensing.rtcsi_decode_cpp_capture",
        "--metadata", str(remote_dir / "forward.jsonl"),
        "--cf32", str(remote_dir / "forward.cf32"),
        "--output", str(remote_dir / "forward-decoded.jsonl"),
        "--direction", "ab",
        "--round-index-source", "decoded",
        "--detector-metric", str(args.decode_metric),
        "--maximum-round-code-error", str(args.maximum_round_code_error),
        "--infer-round-offset",
        "--expected-rounds", str(rounds),
    )
    decode_reverse = pc2_python(
        "src.python.bf_sensing.rtcsi_decode_cpp_capture",
        "--metadata", str(remote_dir / "reverse.jsonl"),
        "--cf32", str(remote_dir / "reverse.cf32"),
        "--output", str(remote_dir / "reverse-decoded.jsonl"),
        "--direction", "ba",
        "--round-index-source", "capture",
        "--detector-metric", str(args.decode_metric),
    )
    forward_code = run_logged(
        decode_forward, capture_dir / "decode-forward.log"
    )
    reverse_code = run_logged(
        decode_reverse, capture_dir / "decode-reverse.log"
    )
    if forward_code or reverse_code:
        raise RuntimeError(
            f"RTCSI decode failed: forward={forward_code}, reverse={reverse_code}"
        )

    analysis = pc2_python(
        "src.python.bf_sensing.rtcsi_analyze",
        "--forward", str(remote_dir / "forward-decoded.jsonl"),
        "--reverse", str(remote_dir / "reverse-decoded.jsonl"),
        "--output-dir", str(remote_dir / "analysis"),
        "--expected-rounds", str(rounds),
        "--round-period-ms", str(args.round_period_ms),
        "--window-rounds", "128",
        "--hop-rounds", "10",
        "--minimum-received-fraction",
        str(args.minimum_received_fraction),
        "--min-doppler-hz", "1",
        "--max-doppler-hz", "24",
    )
    if args.purpose == "empty-calibration":
        analysis[-1] += " --write-calibration"
    else:
        calibration = args.calibration.resolve()
        if calibration.is_relative_to(args.storage_root.resolve()):
            calibration = remote_path(calibration, args.storage_root.resolve())
        analysis[-1] += f" --calibration {calibration}"
    analysis_code = run_logged(analysis, capture_dir / "analysis.log")
    plan.update(
        {
            "bank_exit_code": bank_code,
            "initiator_exit_code": initiator_code,
            "responder_exit_code": responder_code,
            "decode_forward_exit_code": forward_code,
            "decode_reverse_exit_code": reverse_code,
            "analysis_exit_code": analysis_code,
            "decode_forward_command": decode_forward,
            "decode_reverse_command": decode_reverse,
            "analysis_command": analysis,
            "finished_unix_ns": time.time_ns(),
        }
    )
    manifest_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if analysis_code:
        raise RuntimeError(f"RTCSI analysis failed: {analysis_code}")
    print(capture_dir)
    return capture_dir


def main() -> int:
    args = arguments()
    try:
        run(args)
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
