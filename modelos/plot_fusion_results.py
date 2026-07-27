#!/usr/bin/env python3
"""Plot normalized confusion matrices and learning curves for PG-MEF."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    args = parser.parse_args()

    metrics = json.loads(
        (args.result_dir / "metrics.json").read_text(encoding="utf-8")
    )
    labels = metrics["class_names"]
    matrices = (
        ("Fusión WiFi + 5G", "confusion_matrix"),
        ("WiFi", "wifi_confusion_matrix"),
        ("5G", "fiveg_confusion_matrix"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(20, 6.5), constrained_layout=True)
    for axis, (title, key) in zip(axes, matrices):
        counts = np.asarray(metrics[key], dtype=np.float64)
        normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        image = axis.imshow(normalized, vmin=0, vmax=1, cmap="viridis")
        axis.set_title(title)
        axis.set_xlabel("Predicción")
        axis.set_ylabel("Clase real")
        axis.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
        axis.set_yticks(range(len(labels)), labels, fontsize=7)
        for row in range(len(labels)):
            for column in range(len(labels)):
                if normalized[row, column] >= 0.08:
                    axis.text(
                        column,
                        row,
                        f"{normalized[row, column]:.2f}",
                        ha="center",
                        va="center",
                        fontsize=6,
                        color="white" if normalized[row, column] < 0.65 else "black",
                    )
    figure.colorbar(image, ax=axes, shrink=0.82, label="Proporción por clase real")
    figure.savefig(args.result_dir / "confusion_matrices_normalized.png", dpi=180)
    plt.close(figure)

    with (args.result_dir / "history.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        history = list(csv.DictReader(source))
    epochs = [int(row["epoch"]) for row in history]
    figure, axis = plt.subplots(figsize=(9, 5), constrained_layout=True)
    axis.plot(
        epochs,
        [float(row["validation_macro_f1"]) for row in history],
        label="Fusión",
        linewidth=2,
    )
    axis.plot(
        epochs,
        [float(row["validation_wifi_macro_f1"]) for row in history],
        label="WiFi",
    )
    axis.plot(
        epochs,
        [float(row["validation_fiveg_macro_f1"]) for row in history],
        label="5G",
    )
    axis.axvline(metrics["best_epoch"], color="black", linestyle="--", alpha=0.6)
    axis.set_xlabel("Época")
    axis.set_ylabel("Macro-F1 de validación")
    axis.set_ylim(0, 1.02)
    axis.grid(alpha=0.25)
    axis.legend()
    figure.savefig(args.result_dir / "validation_f1_history.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
