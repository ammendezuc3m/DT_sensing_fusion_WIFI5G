#!/usr/bin/env python3
"""Capture short B210 blocks and retain those with the strongest 32-sample STF metric."""

import argparse
import heapq
from pathlib import Path

import numpy as np
import uhd


def metric_maximum(x: np.ndarray, lag: int = 32, window: int = 128) -> tuple[float, int, float]:
    products = x[:-lag] * np.conj(x[lag:])
    delayed = np.abs(x[lag:]) ** 2
    corr = np.cumsum(products, dtype=np.complex128)
    power = np.cumsum(delayed, dtype=np.float64)
    corr[window:] -= corr[:-window]
    power[window:] -= power[:-window]
    corr = corr[window-1:]
    power = power[window-1:]
    metric = np.abs(corr) ** 2 / (power ** 2 + 1e-20)
    index = int(np.argmax(metric))
    return float(metric[index]), index, float(power[index] / window)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--duration-s", type=float, default=4.0)
    p.add_argument("--output", type=Path, default=Path("/tmp/he40-rf-diagnostic.npz"))
    p.add_argument("--device-args", required=True)
    args = p.parse_args()
    usrp = uhd.usrp.MultiUSRP(args.device_args)
    usrp.set_rx_rate(40e6, 0)
    usrp.set_rx_freq(2.462e9, 0)
    usrp.set_rx_gain(55, 0)
    usrp.set_rx_bandwidth(40e6, 0)
    usrp.set_rx_antenna("RX2", 0)
    stream = usrp.get_rx_stream(uhd.usrp.StreamArgs("fc32", "sc16"))
    md = uhd.types.RXMetadata()
    command = uhd.types.StreamCMD(uhd.types.StreamMode.start_cont)
    command.stream_now = True
    stream.issue_stream_cmd(command)
    block_samples = 400_000
    blocks = int(np.ceil(args.duration_s * 40e6 / block_samples))
    heap: list[tuple[float, int, np.ndarray, int, float]] = []
    for block_index in range(blocks):
        x = np.empty(block_samples, dtype=np.complex64)
        received = 0
        errors = 0
        while received < block_samples:
            n = stream.recv(x[received:], md, 1.0)
            if md.error_code != uhd.types.RXMetadataErrorCode.none:
                errors += 1
                if md.error_code == uhd.types.RXMetadataErrorCode.timeout:
                    break
            received += n
        if received < 160:
            continue
        x = x[:received]
        # Mantener ligero el hilo de captura para no provocar overflows USB.
        # La métrica STF completa se calcula después solo en los ocho bloques
        # conservados, seleccionados aquí por su pico de amplitud.
        peak = float(np.max(np.abs(x)))
        item = (peak, block_index, x.copy(), 0, 0.0)
        if len(heap) < 8:
            heapq.heappush(heap, item)
        elif peak > heap[0][0]:
            heapq.heapreplace(heap, item)
        if block_index % 50 == 0:
            print(f"DIAG block={block_index}/{blocks} peak={peak:.4f} errors={errors}", flush=True)
    stop = uhd.types.StreamCMD(uhd.types.StreamMode.stop_cont)
    stream.issue_stream_cmd(stop)
    selected_by_peak = sorted(heap, reverse=True)
    selected = []
    for peak, block_index, x, _, _ in selected_by_peak:
        metric, index, power = metric_maximum(x)
        selected.append((peak, block_index, x, index, power, metric))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        blocks=np.stack([item[2] for item in selected]),
        peaks=np.array([item[0] for item in selected]),
        metrics=np.array([item[5] for item in selected]),
        block_indices=np.array([item[1] for item in selected]),
        peak_indices=np.array([item[3] for item in selected]),
        powers=np.array([item[4] for item in selected]),
    )
    print(
        "TOP",
        [
            (round(x[0], 4), x[1], round(x[5], 4), x[3], f"{x[4]:.3e}")
            for x in selected
        ],
    )
    print(args.output)


if __name__ == "__main__":
    main()
