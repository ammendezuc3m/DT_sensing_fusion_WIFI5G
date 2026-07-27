#!/usr/bin/env python3
"""Online WiFi beacon + 5G SSB cell inference for testbed1.

The live mode launches the existing bounded joint-capture program.  While its
receivers are writing to the shared filesystem, this program:

1. converts every decoded beacon timestamp to the common Unix clock;
2. selects the latest valid SSB whose RF-event timestamp precedes the beacon;
3. reads WiFi CSI and the SSB channel estimate H=Y/X;
4. runs the trained fusion model; and
5. prints both the per-pair and rolling-window cell prediction.

Captures are stored outside the training dataset so that an online test cannot
silently become training data.  The offline mode applies the same causal
pairing and inference to an already completed joint capture.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHECKPOINT = Path(
    "/srv/sync-experiments/testbed1/model-training/pg-mef-4x4-v1/"
    "training-v1/best_model.pt"
)
DEFAULT_CSI_ONLY_CHECKPOINT = Path(
    "/srv/sync-experiments/testbed1/model-training/pg-mef-4x4-v1/"
    "training-v1-csi-only/best_model.pt"
)
LIVE_ROOT = Path("/srv/sync-experiments/joint-wifi-5g-dataset")

# Local imports are intentionally resolved from the repository, not from an
# installed package, so the checkpoint and extractor code stay version-aligned.
sys.path.insert(0, str(REPO_ROOT / "modelos"))
sys.path.insert(0, str(REPO_ROOT))

from fusion_model import FusionConfig, WifiFiveGFusionModel  # noqa: E402
from prepare_fusion_dataset import (  # noqa: E402
    binary_complex_array,
    complex_array,
    quality_vector,
)
from src.python.fusion_dataset.dataset_postprocess import (  # noqa: E402
    normalize_wifi_rows,
    timing_event_monotonic_ns,
)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def complete_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read complete JSON lines while tolerating one in-flight final line."""
    if not path.exists():
        return []
    data = path.read_bytes()
    if not data:
        return []
    lines = data.splitlines(keepends=True)
    rows: list[dict[str, Any]] = []
    for index, raw in enumerate(lines):
        if not raw.strip():
            continue
        is_incomplete_tail = index == len(lines) - 1 and not raw.endswith(
            (b"\n", b"\r")
        )
        try:
            rows.append(json.loads(raw))
        except json.JSONDecodeError:
            if is_incomplete_tail:
                break
            raise
    return rows


def latest_previous_ssb(
    ssb_rows: Iterable[dict[str, Any]],
    beacon_time_ns: int,
    maximum_delta_ms: float,
) -> tuple[int, dict[str, Any], float] | None:
    """Return the latest valid SSB at or before the beacon RF event."""
    best: tuple[int, dict[str, Any], int] | None = None
    for row_index, row in enumerate(ssb_rows):
        if not row.get("valid", False):
            continue
        value = row.get("event_unix_ns")
        if value is None:
            continue
        ssb_time_ns = int(value)
        if ssb_time_ns > beacon_time_ns:
            continue
        if best is None or ssb_time_ns > best[2]:
            best = (row_index, row, ssb_time_ns)
    if best is None:
        return None
    delta_ms = (best[2] - beacon_time_ns) / 1e6
    if abs(delta_ms) > maximum_delta_ms:
        return None
    return best[0], best[1], delta_ms


class FusionInference:
    def __init__(
        self,
        checkpoint_path: Path,
        *,
        device_name: str,
        smoothing_window: int,
    ) -> None:
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False,
        )
        self.class_names = [str(value) for value in checkpoint["class_names"]]
        self.quality_mean = np.asarray(
            checkpoint["quality_mean"], dtype=np.float32
        )
        self.quality_std = np.asarray(
            checkpoint["quality_std"], dtype=np.float32
        )
        model_section = checkpoint.get("config", {}).get("model", {})
        self.use_quality_metadata = bool(
            model_section.get(
                "use_quality_metadata",
                not (
                    np.allclose(self.quality_mean, 0.0)
                    and np.allclose(self.quality_std, 1.0)
                ),
            )
        )
        self.model = WifiFiveGFusionModel(
            FusionConfig(**checkpoint["model_config"])
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.checkpoint_path = checkpoint_path
        self.history: deque[np.ndarray] = deque(maxlen=smoothing_window)

    def predict(
        self,
        wifi: dict[str, Any],
        ssb: dict[str, Any],
        ssb_jsonl_path: Path,
        delta_t_ms: float,
        fiveg_array: np.ndarray | None = None,
    ) -> dict[str, Any]:
        wifi_array = complex_array(wifi, 52, "online WiFi row")
        if fiveg_array is None:
            fiveg_array, _ = binary_complex_array(
                ssb,
                ssb_jsonl_path,
                (240, 4),
            )
        quality = np.nan_to_num(
            quality_vector(wifi, ssb),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        model_delta = float(delta_t_ms)
        if self.use_quality_metadata:
            quality = (quality - self.quality_mean) / self.quality_std
        else:
            quality = np.zeros_like(quality)
            model_delta = 0.0

        with torch.inference_mode():
            outputs = self.model(
                torch.from_numpy(wifi_array[None]).to(self.device),
                torch.from_numpy(fiveg_array[None]).to(self.device),
                torch.from_numpy(quality[None].astype(np.float32)).to(
                    self.device
                ),
                torch.tensor(
                    [model_delta],
                    dtype=torch.float32,
                    device=self.device,
                ),
            )
            probabilities = (
                torch.softmax(outputs["logits"], dim=1)[0].cpu().numpy()
            )
            wifi_probabilities = (
                torch.softmax(outputs["wifi_logits"], dim=1)[0].cpu().numpy()
            )
            fiveg_probabilities = (
                torch.softmax(outputs["fiveg_logits"], dim=1)[0].cpu().numpy()
            )
            reliability = outputs["reliability"][0].cpu().numpy()
            coordinates = outputs["coordinates"][0].cpu().numpy()

        self.history.append(probabilities)
        smoothed = np.mean(np.stack(tuple(self.history)), axis=0)
        raw_index = int(np.argmax(probabilities))
        stable_index = int(np.argmax(smoothed))
        wifi_index = int(np.argmax(wifi_probabilities))
        fiveg_index = int(np.argmax(fiveg_probabilities))
        top_indices = np.argsort(probabilities)[::-1][:3]
        return {
            "predicted_cell": self.class_names[raw_index],
            "confidence": float(probabilities[raw_index]),
            "stable_cell": self.class_names[stable_index],
            "stable_confidence": float(smoothed[stable_index]),
            "smoothing_samples": len(self.history),
            "wifi_cell": self.class_names[wifi_index],
            "wifi_confidence": float(wifi_probabilities[wifi_index]),
            "fiveg_cell": self.class_names[fiveg_index],
            "fiveg_confidence": float(fiveg_probabilities[fiveg_index]),
            "reliability_wifi": float(reliability[0]),
            "reliability_5g": float(reliability[1]),
            "coordinate_normalized": [
                float(coordinates[0]),
                float(coordinates[1]),
            ],
            "top3": [
                {
                    "cell": self.class_names[int(index)],
                    "probability": float(probabilities[index]),
                }
                for index in top_indices
            ],
        }


def print_prediction(record: dict[str, Any]) -> None:
    expected = record.get("actual_position")
    correct = (
        ""
        if not expected
        else f" | correct={'yes' if record['stable_cell'] == expected else 'no'}"
    )
    print(
        "INFERENCE "
        f"| processed={record.get('inference_index', '?')} "
        f"| beacon={record['packet_counter']} "
        f"| ssb={record['ssb_iteration']} "
        f"| dt_ms={record['delta_t_ms']:.3f} "
        f"| raw={record['predicted_cell']} "
        f"({100.0 * record['confidence']:.1f}%) "
        f"| stable={record['stable_cell']} "
        f"({100.0 * record['stable_confidence']:.1f}%, "
        f"n={record['smoothing_samples']}) "
        f"| wifi={record['wifi_cell']} "
        f"| 5g={record['fiveg_cell']}"
        f"{correct}",
        flush=True,
    )


def infer_one(
    engine: FusionInference,
    wifi: dict[str, Any],
    ssb_rows: list[dict[str, Any]],
    ssb_path: Path,
    maximum_delta_ms: float,
    actual_position: str | None,
    hssb_stream: bytearray | None = None,
) -> dict[str, Any] | None:
    selected = latest_previous_ssb(
        ssb_rows,
        int(wifi["event_unix_ns"]),
        maximum_delta_ms,
    )
    if selected is None:
        return None
    ssb_index, ssb, delta_ms = selected
    fiveg_array = None
    if hssb_stream is not None:
        descriptor = ssb.get("hssb_binary")
        if not isinstance(descriptor, dict):
            raise ValueError("live SSB row has no hssb_binary descriptor")
        if descriptor.get("dtype") != "complex64":
            raise ValueError("live SSB binary dtype is not complex64")
        if descriptor.get("shape") != [240, 4]:
            raise ValueError("live SSB binary shape is not [240,4]")
        offset = int(descriptor["byte_offset"])
        byte_count = 240 * 4 * np.dtype(np.complex64).itemsize
        end = offset + byte_count
        if offset < 0 or end > len(hssb_stream):
            raise ValueError(
                f"live HSSB bytes not ready: need {end}, have {len(hssb_stream)}"
            )
        # Copy the slice so a later bytearray resize cannot invalidate the
        # NumPy view while PyTorch is consuming it.
        values = np.frombuffer(
            bytes(hssb_stream[offset:end]),
            dtype=np.complex64,
        ).reshape((240, 4), order="C")
        fiveg_array = np.stack(
            (values.real, values.imag),
            axis=-1,
        ).astype(np.float32)
    prediction = engine.predict(
        wifi,
        ssb,
        ssb_path,
        delta_ms,
        fiveg_array=fiveg_array,
    )
    prediction.update(
        {
            "schema": "online_wifi_5g_cell_inference_v1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "pairing_policy": "latest_valid_ssb_before_beacon",
            "maximum_delta_ms": maximum_delta_ms,
            "packet_counter": int(wifi["packet_counter"]),
            "wifi_event_unix_ns": int(wifi["event_unix_ns"]),
            "ssb_row_index": ssb_index,
            "ssb_iteration": ssb.get("iteration"),
            "ssb_event_unix_ns": int(ssb["event_unix_ns"]),
            "delta_t_ms": delta_ms,
            "actual_position": actual_position,
            "checkpoint": str(engine.checkpoint_path),
            "uses_quality_metadata": engine.use_quality_metadata,
        }
    )
    return prediction


def write_record(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")
    handle.flush()


def run_offline(args: argparse.Namespace, engine: FusionInference) -> int:
    run_dir = args.offline_run.resolve()
    wifi_path = run_dir / "rx_wifi" / "features-common-time.jsonl"
    ssb_path = run_dir / "rx_5g" / "hssb.jsonl"
    wifi_rows = complete_jsonl(wifi_path)
    ssb_rows = complete_jsonl(ssb_path)
    if not wifi_rows or not ssb_rows:
        raise RuntimeError(f"capture is incomplete: {run_dir}")
    inferred = 0
    correct = 0
    limit = args.max_predictions or len(wifi_rows)
    for wifi in wifi_rows:
        if inferred >= limit:
            break
        record = infer_one(
            engine,
            wifi,
            ssb_rows,
            ssb_path,
            args.maximum_pair_delta_ms,
            args.actual_position,
        )
        if record is None:
            continue
        inferred += 1
        correct += int(
            bool(args.actual_position)
            and record["stable_cell"] == args.actual_position
        )
        print_prediction(record)
    print(
        "INFERENCE_SUMMARY "
        f"| mode=offline | pairs={inferred} "
        f"| stable_final={engine.class_names[int(np.argmax(np.mean(np.stack(tuple(engine.history)), axis=0)))] if engine.history else 'none'}"
        + (
            f" | running_accuracy={100.0 * correct / inferred:.1f}%"
            if args.actual_position and inferred
            else ""
        ),
        flush=True,
    )
    return 0 if inferred else 2


def capture_command(args: argparse.Namespace, run_id: str) -> list[str]:
    position = args.actual_position or "UNLABELED"
    command = [
        sys.executable,
        str(REPO_ROOT / "tests/fusion_dataset/run_joint_wifi_5g_capture.py"),
        "--position",
        position,
        "--condition",
        "other",
        "--subject-id",
        "online-inference",
        "--notes",
        "online inference capture; excluded from testbed1 training dataset",
        "--num-beacons",
        str(args.num_beacons),
        "--status-every-beacons",
        str(args.status_every_beacons),
        "--detector-threshold",
        str(args.detector_threshold),
        "--maximum-pair-delta-ms",
        str(args.maximum_pair_delta_ms),
        "--wifi-rx-gain",
        str(args.wifi_rx_gain),
        "--wifi-tx-gain",
        str(args.wifi_tx_gain),
        "--wifi-tx-amplitude",
        str(args.wifi_tx_amplitude),
        "--run-id",
        run_id,
    ]
    return command


def wait_for_live_paths(run_dir: Path, process: subprocess.Popen[Any]) -> None:
    required = (
        run_dir / "clock-anchors" / "wifi-rx.json",
        run_dir / "rx_wifi" / "features.jsonl",
        run_dir / "rx_wifi" / "frame-timings.jsonl",
        run_dir / "rx_5g" / "hssb.jsonl",
    )
    deadline = time.monotonic() + 120.0
    while time.monotonic() < deadline:
        if all(path.exists() for path in required):
            return
        if process.poll() is not None:
            raise RuntimeError(
                f"joint capture exited before online files were ready: "
                f"code={process.returncode}"
            )
        time.sleep(0.25)
    raise RuntimeError("timeout waiting for online capture files")


class RemoteJsonlTail:
    """Stream an actively written JSONL from the receiver host over SSH."""

    def __init__(self, host: str, path: Path) -> None:
        self.rows: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
        self.errors: queue.SimpleQueue[BaseException] = queue.SimpleQueue()
        self.process = subprocess.Popen(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                host,
                "tail",
                "-n",
                "+1",
                "-F",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            for raw in iter(self.process.stdout.readline, b""):
                if raw.strip():
                    self.rows.put(json.loads(raw))
        except BaseException as error:
            self.errors.put(error)

    def drain(self) -> list[dict[str, Any]]:
        if not self.errors.empty():
            raise RuntimeError("remote JSONL stream failed") from self.errors.get()
        output = []
        while True:
            try:
                output.append(self.rows.get_nowait())
            except queue.Empty:
                return output

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.thread.join(timeout=1)


class RemoteBinaryTail:
    """Stream an actively appended binary file from its writer host."""

    def __init__(self, host: str, path: Path) -> None:
        self.chunks: queue.SimpleQueue[bytes] = queue.SimpleQueue()
        self.errors: queue.SimpleQueue[BaseException] = queue.SimpleQueue()
        self.process = subprocess.Popen(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                host,
                "tail",
                "-c",
                "+1",
                "-F",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            while True:
                chunk = os.read(self.process.stdout.fileno(), 1024 * 1024)
                if not chunk:
                    return
                self.chunks.put(chunk)
        except BaseException as error:
            self.errors.put(error)

    def drain_into(self, target: bytearray) -> int:
        if not self.errors.empty():
            raise RuntimeError("remote binary stream failed") from self.errors.get()
        added = 0
        while True:
            try:
                chunk = self.chunks.get_nowait()
            except queue.Empty:
                return added
            target.extend(chunk)
            added += len(chunk)

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.thread.join(timeout=1)


def enrich_streamed_wifi_rows(
    features: list[dict[str, Any]],
    timings: list[dict[str, Any]],
    feature_queues: dict[int, deque[dict[str, Any]]],
    timing_queues: dict[int, deque[dict[str, Any]]],
    output: list[dict[str, Any]],
    clock_offset_ns: int,
) -> None:
    """Join the two receiver-host streams and create common-clock WiFi rows."""
    for feature in features:
        feature_queues[int(feature["packet_counter"])].append(feature)
    for timing in timings:
        timing_queues[int(timing["packet_counter"])].append(timing)
    for counter in sorted(set(feature_queues) & set(timing_queues)):
        while feature_queues[counter] and timing_queues[counter]:
            feature = feature_queues[counter].popleft()
            timing = timing_queues[counter].popleft()
            event_monotonic_ns = timing_event_monotonic_ns(timing)
            enriched = dict(feature)
            enriched.update(
                {
                    "joint_dataset_schema": "joint_wifi_common_time_v1",
                    "source_row_index": len(output),
                    "event_monotonic_ns": event_monotonic_ns,
                    "event_unix_ns": event_monotonic_ns + clock_offset_ns,
                }
            )
            output.append(enriched)


def run_live(args: argparse.Namespace, engine: FusionInference) -> int:
    run_id = f"online-inference-{utc_stamp()}"
    run_dir = LIVE_ROOT / run_id
    command = capture_command(args, run_id)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    print(
        "ONLINE_SETUP "
        f"| run_id={run_id} | checkpoint={engine.checkpoint_path} "
        f"| causal_pairing=latest_ssb_before_beacon "
        f"| smoothing_window={engine.history.maxlen}",
        flush=True,
    )
    if args.dry_run:
        print(
            "CAPTURE_COMMAND | "
            + subprocess.list2cmdline(command),
            flush=True,
        )
        return 0
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
    )
    inferred = 0
    skipped = 0
    correct = 0
    streams: list[RemoteJsonlTail | RemoteBinaryTail] = []
    try:
        wait_for_live_paths(run_dir, process)
        anchor_path = run_dir / "clock-anchors" / "wifi-rx.json"
        ssb_path = run_dir / "rx_5g" / "hssb.jsonl"
        remote_run = (
            Path("/mnt/sync-experiments")
            / run_dir.relative_to(Path("/srv/sync-experiments"))
        )
        wifi_feature_stream = RemoteJsonlTail(
            "pc2",
            remote_run / "rx_wifi" / "features.jsonl",
        )
        wifi_timing_stream = RemoteJsonlTail(
            "pc2",
            remote_run / "rx_wifi" / "frame-timings.jsonl",
        )
        ssb_stream = RemoteJsonlTail(
            "pc1",
            remote_run / "rx_5g" / "hssb.jsonl",
        )
        hssb_binary_stream = RemoteBinaryTail(
            "pc1",
            remote_run / "rx_5g" / "hssb.cf32",
        )
        streams = [
            wifi_feature_stream,
            wifi_timing_stream,
            ssb_stream,
            hssb_binary_stream,
        ]
        anchor = json.loads(anchor_path.read_text(encoding="utf-8"))
        clock_offset_ns = int(anchor["unix_minus_monotonic_ns"])
        feature_queues: dict[int, deque[dict[str, Any]]] = defaultdict(deque)
        timing_queues: dict[int, deque[dict[str, Any]]] = defaultdict(deque)
        wifi_rows: list[dict[str, Any]] = []
        ssb_rows: list[dict[str, Any]] = []
        hssb_bytes = bytearray()
        output_dir = run_dir / "online-inference"
        output_dir.mkdir(exist_ok=True)
        predictions_path = output_dir / "predictions.jsonl"
        next_wifi_index = 0
        pending_since: dict[int, float] = {}
        final_idle_rounds = 0
        last_display_monotonic = -math.inf
        pending_display: dict[str, Any] | None = None

        with predictions_path.open("w", encoding="utf-8") as output:
            while True:
                streamed_features = wifi_feature_stream.drain()
                streamed_timings = wifi_timing_stream.drain()
                streamed_ssb = ssb_stream.drain()
                binary_added = hssb_binary_stream.drain_into(hssb_bytes)
                ssb_rows.extend(streamed_ssb)
                enrich_streamed_wifi_rows(
                    streamed_features,
                    streamed_timings,
                    feature_queues,
                    timing_queues,
                    wifi_rows,
                    clock_offset_ns,
                )

                while next_wifi_index < len(wifi_rows):
                    pending_since[next_wifi_index] = time.monotonic()
                    next_wifi_index += 1

                progressed = False
                for index in list(pending_since):
                    # Allow the parallel 5G processor and shared filesystem to
                    # publish all SSBs preceding this beacon before selection.
                    if (
                        process.poll() is None
                        and time.monotonic() - pending_since[index]
                        < args.pairing_grace_s
                    ):
                        continue
                    wifi = wifi_rows[index]
                    try:
                        record = infer_one(
                            engine,
                            wifi,
                            ssb_rows,
                            ssb_path,
                            args.maximum_pair_delta_ms,
                            args.actual_position,
                            hssb_stream=hssb_bytes,
                        )
                    except (OSError, ValueError):
                        # The JSON descriptor can precede its binary bytes by a
                        # few milliseconds on the independent SSH streams.
                        if process.poll() is None:
                            continue
                        raise
                    if record is None:
                        if process.poll() is None:
                            continue
                        skipped += 1
                        print(
                            "INFERENCE_SKIP "
                            f"| beacon={wifi.get('packet_counter')} "
                            "| reason=no_previous_ssb_within_limit",
                            flush=True,
                        )
                    else:
                        inferred += 1
                        record["inference_index"] = inferred
                        correct += int(
                            bool(args.actual_position)
                            and record["stable_cell"] == args.actual_position
                        )
                        write_record(output, record)
                        # Every pair is inferred and persisted, but the terminal
                        # receives only the newest state at the requested rate.
                        # This prevents a backlog from flooding an SSH/mobile
                        # terminal when CPU inference catches up in a burst.
                        pending_display = record
                        now = time.monotonic()
                        if (
                            now - last_display_monotonic
                            >= args.display_interval_s
                        ):
                            print_prediction(pending_display)
                            pending_display = None
                            last_display_monotonic = now
                    del pending_since[index]
                    progressed = True

                if process.poll() is not None and not pending_since:
                    # Drain the four SSH pipes briefly after the writers exit.
                    received_stream_data = bool(
                        streamed_features
                        or streamed_timings
                        or streamed_ssb
                        or binary_added
                    )
                    if progressed or received_stream_data:
                        final_idle_rounds = 0
                    else:
                        final_idle_rounds += 1
                    if final_idle_rounds >= 10:
                        break
                else:
                    final_idle_rounds = 0
                if not progressed:
                    time.sleep(0.1)

        if pending_display is not None:
            print_prediction(pending_display)
        for stream in streams:
            stream.close()
        streams.clear()
        return_code = process.wait()
        summary = {
            "schema": "online_wifi_5g_inference_summary_v1",
            "run_id": run_id,
            "capture_return_code": return_code,
            "checkpoint": str(engine.checkpoint_path),
            "uses_quality_metadata": engine.use_quality_metadata,
            "pairing_policy": "latest_valid_ssb_before_beacon",
            "inferred_pairs": inferred,
            "skipped_beacons": skipped,
            "actual_position": args.actual_position,
            "running_stable_accuracy": (
                correct / inferred
                if args.actual_position and inferred
                else None
            ),
            "predictions_path": str(predictions_path),
        }
        (output_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            "INFERENCE_SUMMARY "
            f"| mode=online | capture_code={return_code} "
            f"| pairs={inferred} | skipped={skipped} "
            f"| output={predictions_path}"
            + (
                f" | running_accuracy={100.0 * correct / inferred:.1f}%"
                if args.actual_position and inferred
                else ""
            ),
            flush=True,
        )
        return return_code if return_code != 0 else (0 if inferred else 2)
    except BaseException:
        for stream in streams:
            stream.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Infer testbed1 cells from causal WiFi beacon + previous 5G SSB pairs."
        )
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--csi-only",
        action="store_true",
        help=(
            "Use the CSI-only checkpoint, which avoids quality/timing metadata "
            "but had slightly lower pilot accuracy."
        ),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--smoothing-window", type=int, default=15)
    parser.add_argument("--maximum-pair-delta-ms", type=float, default=30.0)
    parser.add_argument(
        "--pairing-grace-s",
        type=float,
        default=0.15,
        help="Wait for delayed SSB publication before causal pairing.",
    )
    parser.add_argument(
        "--actual-position",
        help=(
            "Optional ground-truth label used only to report accuracy; it is "
            "never passed to the model and is not required for inference."
        ),
    )
    parser.add_argument(
        "--display-interval-s",
        type=float,
        default=1.0,
        help=(
            "Maximum terminal update rate. Every pair is still inferred and "
            "written to predictions.jsonl."
        ),
    )
    parser.add_argument("--offline-run", type=Path)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the live capture command without starting receivers or RF.",
    )
    parser.add_argument(
        "--max-predictions",
        type=int,
        help="Offline verification limit; omitted means all valid causal pairs.",
    )
    parser.add_argument("--num-beacons", type=int, default=300)
    parser.add_argument("--status-every-beacons", type=int, default=50)
    parser.add_argument("--detector-threshold", type=float, default=0.70)
    parser.add_argument("--wifi-rx-gain", type=float, default=60.0)
    parser.add_argument("--wifi-tx-gain", type=float, default=65.0)
    parser.add_argument("--wifi-tx-amplitude", type=float, default=0.80)
    args = parser.parse_args()
    if args.csi_only:
        if args.checkpoint != DEFAULT_CHECKPOINT:
            parser.error("--csi-only and an explicit --checkpoint are mutually exclusive")
        args.checkpoint = DEFAULT_CSI_ONLY_CHECKPOINT
    if args.smoothing_window < 1:
        parser.error("--smoothing-window must be positive")
    if args.maximum_pair_delta_ms <= 0:
        parser.error("--maximum-pair-delta-ms must be positive")
    if args.pairing_grace_s < 0:
        parser.error("--pairing-grace-s cannot be negative")
    if args.display_interval_s <= 0:
        parser.error("--display-interval-s must be positive")
    if args.num_beacons < 1:
        parser.error("--num-beacons must be positive")
    if args.max_predictions is not None and args.max_predictions < 1:
        parser.error("--max-predictions must be positive")
    return args


def main() -> int:
    args = parse_args()
    engine = FusionInference(
        args.checkpoint,
        device_name=args.device,
        smoothing_window=args.smoothing_window,
    )
    print(
        "MODEL_READY "
        f"| classes={len(engine.class_names)} "
        f"| device={engine.device} "
        f"| quality_metadata={'on' if engine.use_quality_metadata else 'off'}",
        flush=True,
    )
    if args.offline_run:
        return run_offline(args, engine)
    return run_live(args, engine)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("INTERRUPTED", file=sys.stderr)
        raise SystemExit(130)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2)
