#!/usr/bin/env python3
"""Run short, isolated WiFi link tests at increasing RX gains."""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from tests.fusion_dataset.run_joint_wifi_5g_capture import (
    BEACON_PERIOD_SECONDS,
    PC2_REPO,
    PC3_PYTHONPATH,
    PC3_REPO,
    PC3_UHD_PYTHON,
    wait_for_text,
    write_wifi_config,
)


LOCAL_ROOT = Path("/srv/sync-experiments")
REMOTE_ROOT = Path("/mnt/sync-experiments")


def remote(path: Path) -> Path:
    return REMOTE_ROOT / path.relative_to(LOCAL_ROOT)


def rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def stats(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "min": None, "max": None}
    return {
        "count": len(values),
        "mean": statistics.mean(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gains", type=int, nargs="+", default=[45, 55, 65])
    parser.add_argument("--num-beacons", type=int, default=100)
    parser.add_argument("--tx-gain", type=float, default=76.0)
    parser.add_argument("--detector-threshold", type=float, default=0.70)
    parser.add_argument("--stop-ratio", type=float, default=0.80)
    args = parser.parse_args()
    if args.num_beacons < 1:
        parser.error("--num-beacons must be positive")
    if any(not 0 <= gain <= 76 for gain in args.gains):
        parser.error("RX gains must be in 0..76 dB")
    if not 0 <= args.tx_gain <= 89.8:
        parser.error("--tx-gain must be in 0..89.8 dB")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    root = (
        LOCAL_ROOT
        / "testbed1"
        / "smoke"
        / f"wifi-gain-sweep-{stamp}"
    )
    root.mkdir(parents=True)
    preflight = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=8",
            "pc2",
            "uhd_find_devices",
            "--args",
            "serial=CHANGE_ME_USRP_SERIAL",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    (root / "preflight-tx.log").write_text(
        preflight.stdout,
        encoding="utf-8",
    )
    if preflight.returncode != 0 or "CHANGE_ME_USRP_SERIAL" not in preflight.stdout:
        raise RuntimeError("WiFi TX preflight failed")

    summaries = []
    for test_index, gain in enumerate(args.gains):
        test_dir = root / f"rx-gain-{gain:02d}"
        rx_dir = test_dir / "rx_wifi"
        tx_dir = test_dir / "tx_wifi"
        rx_dir.mkdir(parents=True)
        tx_dir.mkdir()
        remote_test = remote(test_dir)
        experiment_id = (
            int(time.time_ns() // 1_000_000) + test_index
        ) & 0xFFFF or 1
        config = test_dir / "wifi-effective-config.json"
        write_wifi_config(
            config,
            remote_test / "rx_wifi",
            args.detector_threshold,
            experiment_id,
        )
        payload = json.loads(config.read_text(encoding="utf-8"))
        payload["input"]["gain_db"] = gain
        config.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        duration = args.num_beacons * BEACON_PERIOD_SECONDS + 10.0
        helper = PC3_REPO / "tests/bf_like/campaign/run_receiver_for_duration.py"
        rx_command = [
            "ssh",
            "pc3pc4",
            "/usr/bin/python3",
            "-u",
            str(helper),
            "--binary",
            str(PC3_REPO / "build/cpp/online_waveform_pipeline"),
            "--config",
            str(remote_test / "wifi-effective-config.json"),
            "--cwd",
            str(PC3_REPO),
            "--duration-s",
            str(duration),
        ]
        tx_command = [
            "ssh",
            "pc2",
            "env",
            f"PYTHONPATH={PC2_REPO}",
            "/usr/bin/python3",
            "-u",
            "-m",
            "src.python.wifi_sensing.tx_wifi_usrp",
            "--mode",
            "beacon",
            "--serial",
            "CHANGE_ME_USRP_SERIAL",
            "--freq",
            "2.462e9",
            "--rate",
            "20e6",
            "--bandwidth",
            "20e6",
            "--gain",
            str(args.tx_gain),
            "--amplitude",
            "0.55",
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
            str(experiment_id),
            "--transmitter-id",
            "1",
            "--tx-strategy",
            "timed",
            "--start-delay-sec",
            "2",
            "--progress-every",
            "25",
            "--save-first-npz",
            str(remote_test / "tx_wifi" / "first-packet.npz"),
            "--local-json",
            str(remote_test / "tx_wifi" / "state.json"),
        ]
        rx_log_path = rx_dir / "process.log"
        tx_log_path = tx_dir / "process.log"
        print(f"GAIN_TEST | gain_db={gain} | starting", flush=True)
        with rx_log_path.open("w", encoding="utf-8") as rx_log:
            rx_process = subprocess.Popen(
                rx_command,
                stdout=rx_log,
                stderr=subprocess.STDOUT,
            )
            try:
                wait_for_text(
                    rx_process,
                    rx_log_path,
                    "STATUS | rate=",
                    30.0,
                )
                time.sleep(2.0)
                with tx_log_path.open("w", encoding="utf-8") as tx_log:
                    tx_result = subprocess.run(
                        tx_command,
                        stdout=tx_log,
                        stderr=subprocess.STDOUT,
                        check=False,
                    )
                rx_code = rx_process.wait(timeout=duration + 15.0)
            except Exception:
                if rx_process.poll() is None:
                    rx_process.terminate()
                    rx_process.wait(timeout=10)
                raise
        feature_rows = rows(rx_dir / "features.jsonl")
        log_text = rx_log_path.read_text(
            encoding="utf-8",
            errors="replace",
        )
        final = {}
        for label, key in (
            ("Candidatos", "candidates"),
            ("Sincronizados", "synchronized"),
            ("Decodificados", "decoded"),
            ("Guardados JSONL", "saved_jsonl"),
        ):
            found = re.findall(rf"^{label}\s*:\s*(\d+)", log_text, re.M)
            final[key] = int(found[-1]) if found else None
        summary = {
            "gain_db": gain,
            "tx_gain_db": args.tx_gain,
            "requested_beacons": args.num_beacons,
            "rx_exit_code": rx_code,
            "tx_exit_code": tx_result.returncode,
            "received_beacons": len(feature_rows),
            "reception_ratio": len(feature_rows) / args.num_beacons,
            "snr_db": stats(
                [float(row["snr_db"]) for row in feature_rows]
            ),
            "power_dbfs": stats(
                [float(row["power_dbfs"]) for row in feature_rows]
            ),
            "decoder": final,
        }
        summaries.append(summary)
        (test_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            f"GAIN_RESULT | gain_db={gain} "
            f"| received={len(feature_rows)}/{args.num_beacons} "
            f"| ratio={summary['reception_ratio']:.3f} "
            f"| synchronized={final['synchronized']} "
            f"| decoded={final['decoded']}",
            flush=True,
        )
        if (
            tx_result.returncode == 0
            and rx_code == 0
            and summary["reception_ratio"] >= args.stop_ratio
        ):
            break
    output = {
        "schema": "wifi_gain_sweep_v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "num_beacons_per_gain": args.num_beacons,
        "detector_threshold": args.detector_threshold,
        "tx_gain_db": args.tx_gain,
        "stop_ratio": args.stop_ratio,
        "results": summaries,
    }
    (root / "summary.json").write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(root)
    return 0


if __name__ == "__main__":
    lock_path = (
        LOCAL_ROOT / "campaigns" / ".wifi_hardware_campaign.lock"
    )
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        raise SystemExit(main())
