#!/usr/bin/env python3
"""Entrena y evalúa el modelo WiFi+5G sin mezclar sesiones entre splits."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import Tensor
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from fusion_model import (
    FusionConfig,
    WifiFiveGFusionModel,
    compute_fusion_loss,
)


class FusionDataset(Dataset[dict[str, Tensor]]):
    def __init__(
        self,
        arrays: dict[str, np.ndarray],
        indices: np.ndarray,
        quality_mean: np.ndarray,
        quality_std: np.ndarray,
        coordinates: np.ndarray,
        domain_ids: np.ndarray,
        augment: bool,
    ) -> None:
        self.arrays = arrays
        self.indices = indices
        self.quality_mean = quality_mean
        self.quality_std = quality_std
        self.coordinates = coordinates
        self.domain_ids = domain_ids
        self.augment = augment

    def __len__(self) -> int:
        return len(self.indices)

    @staticmethod
    def _augment_complex(values: Tensor, max_mask: int) -> Tensor:
        # Invariancias de hardware: fase común, pendiente de timing, ganancia,
        # respuesta suave del frontend, ruido y pérdidas locales.
        angle = (torch.rand(()) * 2.0 - 1.0) * math.pi
        frequency = torch.linspace(
            -1.0, 1.0, values.shape[0], dtype=values.dtype
        )
        slope = torch.randn(()) * 1.25
        phase = angle + slope * frequency
        phase_shape = (values.shape[0],) + (1,) * (values.ndim - 2)
        phase = phase.reshape(phase_shape)
        real = values[..., 0]
        imag = values[..., 1]
        cosine = torch.cos(phase)
        sine = torch.sin(phase)
        values = torch.stack(
            (
                real * cosine - imag * sine,
                real * sine + imag * cosine,
            ),
            dim=-1,
        )
        if values.ndim == 3:
            # Cada símbolo 5G puede arrancar con un offset de fase residual.
            symbol_phase = torch.randn(values.shape[1]) * 0.35
            symbol_cosine = torch.cos(symbol_phase)[None]
            symbol_sine = torch.sin(symbol_phase)[None]
            real = values[..., 0]
            imag = values[..., 1]
            values = torch.stack(
                (
                    real * symbol_cosine - imag * symbol_sine,
                    real * symbol_sine + imag * symbol_cosine,
                ),
                dim=-1,
            )
        values = values * torch.exp(torch.randn(()) * 0.04)
        ripple = 1.0 + torch.randn(()) * 0.05 * frequency
        ripple_shape = (values.shape[0],) + (1,) * (values.ndim - 1)
        values = values * ripple.reshape(ripple_shape)
        rms = values.square().mean().sqrt().clamp_min(1e-7)
        values = values + torch.randn_like(values) * rms * 0.012
        if torch.rand(()) < 0.25:
            length = int(torch.randint(1, max_mask + 1, ()).item())
            start = int(torch.randint(0, values.shape[0] - length + 1, ()).item())
            values[start : start + length] = 0.0
        return values

    def __getitem__(self, item: int) -> dict[str, Tensor]:
        index = int(self.indices[item])
        wifi = torch.from_numpy(self.arrays["wifi"][index].copy())
        fiveg = torch.from_numpy(self.arrays["fiveg"][index].copy())
        if self.augment:
            wifi = self._augment_complex(wifi, max_mask=4)
            fiveg = self._augment_complex(fiveg, max_mask=12)
        label = int(self.arrays["labels"][index])
        coordinate = self.coordinates[label].copy()
        occupied = bool(np.isfinite(coordinate).all())
        if not occupied:
            coordinate[:] = 0.0
        return {
            "wifi": wifi,
            "fiveg": fiveg,
            "quality": torch.from_numpy(
                (
                    (self.arrays["quality"][index] - self.quality_mean)
                    / self.quality_std
                ).astype(np.float32)
            ),
            "delta_t_ms": torch.tensor(
                self.arrays["delta_t_ms"][index], dtype=torch.float32
            ),
            "label": torch.tensor(label, dtype=torch.long),
            "coordinate": torch.from_numpy(coordinate.astype(np.float32)),
            "occupied": torch.tensor(occupied, dtype=torch.bool),
            "domain": torch.tensor(self.domain_ids[index], dtype=torch.long),
        }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    required = {
        "wifi",
        "fiveg",
        "quality",
        "labels",
        "delta_t_ms",
        "groups",
        "sessions",
        "class_names",
    }
    missing = required - arrays.keys()
    if missing:
        raise ValueError(f"Dataset incompleto, faltan: {sorted(missing)}")
    if arrays["wifi"].shape[1:] != (52, 2):
        raise ValueError(f"Forma WiFi incorrecta: {arrays['wifi'].shape}")
    if arrays["fiveg"].shape[1:] != (240, 4, 2):
        raise ValueError(f"Forma 5G incorrecta: {arrays['fiveg'].shape}")
    return arrays


def split_by_group(
    labels: np.ndarray,
    groups: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split estratificado por sesiones completas, nunca por paquetes."""
    if not np.isclose(train_fraction + validation_fraction + test_fraction, 1.0):
        raise ValueError("Las fracciones train/validation/test deben sumar 1")
    rng = np.random.default_rng(seed)
    group_to_label: dict[str, int] = {}
    for group in np.unique(groups):
        group_labels = np.unique(labels[groups == group])
        if len(group_labels) != 1:
            raise ValueError(
                f"La sesión {group!r} mezcla clases {group_labels.tolist()}"
            )
        group_to_label[str(group)] = int(group_labels[0])

    split_groups: dict[str, set[str]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }
    for label in np.unique(labels):
        class_groups = np.asarray(
            [
                group
                for group, group_label in group_to_label.items()
                if group_label == int(label)
            ]
        )
        if len(class_groups) < 3:
            raise ValueError(
                f"Clase {label}: hacen falta al menos 3 sesiones "
                f"independientes y solo hay {len(class_groups)}"
            )
        rng.shuffle(class_groups)
        test_count = max(1, int(round(len(class_groups) * test_fraction)))
        validation_count = max(
            1, int(round(len(class_groups) * validation_fraction))
        )
        if test_count + validation_count >= len(class_groups):
            test_count = 1
            validation_count = 1
        split_groups["test"].update(class_groups[:test_count].tolist())
        split_groups["validation"].update(
            class_groups[
                test_count : test_count + validation_count
            ].tolist()
        )
        split_groups["train"].update(
            class_groups[test_count + validation_count :].tolist()
        )

    indices = np.arange(len(labels))
    return tuple(
        indices[np.isin(groups.astype(str), sorted(split_groups[name]))]
        for name in ("train", "validation", "test")
    )


def split_temporal_by_class(
    labels: np.ndarray,
    train_fraction: float,
    validation_fraction: float,
    test_fraction: float,
    gap_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward split inside each class with guard gaps between partitions.

    This is only a pilot protocol for datasets with one session per class. It
    preserves temporal order and ensures that every class appears in every
    partition, but it does not measure cross-session generalization.
    """
    if not np.isclose(train_fraction + validation_fraction + test_fraction, 1.0):
        raise ValueError("Las fracciones train/validation/test deben sumar 1")
    if not 0 <= gap_fraction < 0.1:
        raise ValueError("gap_fraction debe estar en [0, 0.1)")
    train_parts: list[np.ndarray] = []
    validation_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for label in np.unique(labels):
        class_indices = np.flatnonzero(labels == label)
        gap = int(round(len(class_indices) * gap_fraction))
        if gap_fraction > 0:
            gap = max(1, gap)
        usable = len(class_indices) - 2 * gap
        if usable < 10:
            raise ValueError(f"Clase {label}: muy pocas muestras para split temporal")
        train_count = int(np.floor(usable * train_fraction))
        validation_count = int(np.floor(usable * validation_fraction))
        test_count = usable - train_count - validation_count
        if min(train_count, validation_count, test_count) < 1:
            raise ValueError(f"Clase {label}: algún split temporal queda vacío")
        train_end = train_count
        validation_start = train_end + gap
        validation_end = validation_start + validation_count
        test_start = validation_end + gap
        train_parts.append(class_indices[:train_end])
        validation_parts.append(class_indices[validation_start:validation_end])
        test_parts.append(class_indices[test_start:test_start + test_count])
    return (
        np.concatenate(train_parts),
        np.concatenate(validation_parts),
        np.concatenate(test_parts),
    )


def class_weights(labels: np.ndarray, train: np.ndarray, device: torch.device) -> Tensor:
    counts = np.bincount(labels[train], minlength=int(labels.max()) + 1)
    weights = counts.sum() / (len(counts) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def move(batch: dict[str, Tensor], device: torch.device) -> dict[str, Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def domain_strength(epoch: int, epochs: int) -> float:
    progress = min(1.0, epoch / max(1, epochs - 1))
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


def run_epoch(
    model: WifiFiveGFusionModel,
    loader: DataLoader[dict[str, Tensor]],
    device: torch.device,
    loss_options: dict[str, Any],
    optimizer: AdamW | None = None,
    gradient_clip_norm: float = 1.0,
    adversarial_strength: float = 0.0,
) -> dict[str, Any]:
    training = optimizer is not None
    model.train(training)
    losses: list[float] = []
    predictions: list[int] = []
    wifi_predictions: list[int] = []
    fiveg_predictions: list[int] = []
    targets: list[int] = []
    coordinate_errors: list[float] = []
    reliabilities: list[np.ndarray] = []

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for raw_batch in loader:
            batch = move(raw_batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(
                batch["wifi"],
                batch["fiveg"],
                batch["quality"],
                batch["delta_t_ms"],
                domain_strength=adversarial_strength,
            )
            loss, _ = compute_fusion_loss(
                outputs,
                batch["label"],
                batch["coordinate"],
                batch["occupied"],
                domain_labels=batch["domain"],
                **loss_options,
            )
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()
            losses.append(float(loss.detach().cpu()))
            predicted = outputs["logits"].argmax(dim=1)
            predictions.extend(predicted.cpu().tolist())
            wifi_predictions.extend(
                outputs["wifi_logits"].argmax(dim=1).cpu().tolist()
            )
            fiveg_predictions.extend(
                outputs["fiveg_logits"].argmax(dim=1).cpu().tolist()
            )
            targets.extend(batch["label"].cpu().tolist())
            reliabilities.append(outputs["reliability"].detach().cpu().numpy())
            if batch["occupied"].any():
                error = torch.linalg.vector_norm(
                    outputs["coordinates"][batch["occupied"]]
                    - batch["coordinate"][batch["occupied"]],
                    dim=1,
                )
                coordinate_errors.extend(error.detach().cpu().tolist())
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro")),
        "wifi_accuracy": float(accuracy_score(targets, wifi_predictions)),
        "wifi_macro_f1": float(
            f1_score(targets, wifi_predictions, average="macro")
        ),
        "fiveg_accuracy": float(accuracy_score(targets, fiveg_predictions)),
        "fiveg_macro_f1": float(
            f1_score(targets, fiveg_predictions, average="macro")
        ),
        "coordinate_error_normalized_mean": (
            float(np.mean(coordinate_errors)) if coordinate_errors else None
        ),
        "reliability_mean": np.concatenate(reliabilities).mean(axis=0).tolist(),
        "targets": targets,
        "predictions": predictions,
        "wifi_predictions": wifi_predictions,
        "fiveg_predictions": fiveg_predictions,
    }


def serializable_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in metrics.items()
        if key
        not in {
            "targets",
            "predictions",
            "wifi_predictions",
            "fiveg_predictions",
        }
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("fusion_config.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--disable-quality-metadata",
        action="store_true",
        help="Set quality features and delta_t to zero for a CSI-only ablation.",
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.disable_quality_metadata:
        config["model"]["use_quality_metadata"] = False
    seed = int(config["seed"])
    seed_everything(seed)
    arrays = load_npz(args.dataset)
    class_names = arrays["class_names"].tolist()
    if class_names != config["class_names"]:
        raise ValueError(
            f"Orden de clases diferente: dataset={class_names}, "
            f"config={config['class_names']}"
        )

    split_config = config["split"]
    split_mode = split_config.get("mode", "group")
    if (
        not bool(config["model"].get("use_quality_metadata", True))
        and split_mode != "group"
    ):
        raise ValueError(
            "El modelo espacial CSI-only exige split por sesiones completas"
        )
    if split_mode == "group":
        train, validation, test = split_by_group(
            arrays["labels"],
            arrays[split_config["group_key"]],
            split_config["train_fraction"],
            split_config["validation_fraction"],
            split_config["test_fraction"],
            seed,
        )
    elif split_mode == "temporal_stratified":
        train, validation, test = split_temporal_by_class(
            arrays["labels"],
            split_config["train_fraction"],
            split_config["validation_fraction"],
            split_config["test_fraction"],
            float(split_config.get("gap_fraction", 0.0)),
        )
    else:
        raise ValueError(f"Modo de split desconocido: {split_mode!r}")
    use_quality_metadata = bool(
        config["model"].get("use_quality_metadata", True)
    )
    if not use_quality_metadata:
        arrays["quality"] = np.zeros_like(arrays["quality"])
        arrays["delta_t_ms"] = np.zeros_like(arrays["delta_t_ms"])
    # Estadísticas calculadas solo en train: evita fuga de validación/test.
    quality = np.nan_to_num(arrays["quality"], nan=0.0, posinf=0.0, neginf=0.0)
    arrays["quality"] = quality
    quality_mean = quality[train].mean(axis=0)
    quality_std = quality[train].std(axis=0)
    quality_std[quality_std < 1e-6] = 1.0

    coordinate_values = []
    for name in class_names:
        coordinate = config["class_coordinates"][name]
        if coordinate is None:
            coordinate_values.append([np.nan, np.nan])
        else:
            # Normaliza respecto a la extensión nominal de mapa2D.
            coordinate_values.append([coordinate[0] / 8.0, coordinate[1] / 9.0])
    coordinates = np.asarray(coordinate_values, dtype=np.float32)

    domain_weight = float(config["training"]["domain_weight"])
    if split_mode == "temporal_stratified" and domain_weight > 0:
        raise ValueError(
            "La pérdida adversarial de sesión debe ser 0 cuando solo hay una "
            "sesión por clase: sesión y etiqueta están confundidas."
        )
    train_sessions = sorted(set(arrays["sessions"][train].tolist()))
    session_to_domain = (
        {name: index for index, name in enumerate(train_sessions)}
        if domain_weight > 0
        else {}
    )
    domain_ids = np.asarray(
        [session_to_domain.get(name, -1) for name in arrays["sessions"]],
        dtype=np.int64,
    )

    device_name = (
        "cuda"
        if args.device == "auto" and torch.cuda.is_available()
        else ("cpu" if args.device == "auto" else args.device)
    )
    device = torch.device(device_name)
    model_config = FusionConfig(
        num_classes=len(class_names),
        width=int(config["model"]["width"]),
        dropout=float(config["model"]["dropout"]),
        modality_dropout=float(config["model"]["modality_dropout"]),
        quality_features=arrays["quality"].shape[1],
        num_domains=len(session_to_domain),
        use_quality_metadata=use_quality_metadata,
        phase_detrend=bool(config["model"].get("phase_detrend", False)),
    )
    model = WifiFiveGFusionModel(model_config).to(device)

    datasets = {
        "train": FusionDataset(
            arrays, train, quality_mean, quality_std, coordinates, domain_ids, True
        ),
        "validation": FusionDataset(
            arrays,
            validation,
            quality_mean,
            quality_std,
            coordinates,
            domain_ids,
            False,
        ),
        "test": FusionDataset(
            arrays, test, quality_mean, quality_std, coordinates, domain_ids, False
        ),
    }
    training_config = config["training"]
    loaders = {
        name: DataLoader(
            dataset,
            batch_size=int(training_config["batch_size"]),
            shuffle=name == "train",
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        for name, dataset in datasets.items()
    }
    optimizer = AdamW(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=float(training_config["lr_plateau_factor"]),
        patience=int(training_config["lr_plateau_patience"]),
        min_lr=float(training_config["minimum_learning_rate"]),
    )
    loss_options = {
        key: training_config[key]
        for key in (
            "label_smoothing",
            "auxiliary_weight",
            "coordinate_weight",
            "contrastive_weight",
            "domain_weight",
        )
    }
    loss_options["class_weights"] = class_weights(arrays["labels"], train, device)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "best_model.pt"
    history: list[dict[str, Any]] = []
    best_f1 = -math.inf
    stale_epochs = 0
    epochs = int(training_config["epochs"])
    for epoch in range(epochs):
        train_metrics = run_epoch(
            model,
            loaders["train"],
            device,
            loss_options,
            optimizer=optimizer,
            gradient_clip_norm=float(training_config["gradient_clip_norm"]),
            adversarial_strength=domain_strength(epoch, epochs),
        )
        validation_metrics = run_epoch(
            model, loaders["validation"], device, loss_options
        )
        scheduler.step(validation_metrics["macro_f1"])
        row = {
            "epoch": epoch + 1,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"train_{k}": v for k, v in serializable_metrics(train_metrics).items()},
            **{
                f"validation_{k}": v
                for k, v in serializable_metrics(validation_metrics).items()
            },
        }
        history.append(row)
        print(
            f"epoch={epoch + 1:03d} "
            f"train_loss={train_metrics['loss']:.4f} "
            f"val_f1={validation_metrics['macro_f1']:.4f}"
        )
        if validation_metrics["macro_f1"] > best_f1 + 1e-4:
            best_f1 = validation_metrics["macro_f1"]
            stale_epochs = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "model_config": asdict(model_config),
                    "config": config,
                    "class_names": class_names,
                    "quality_mean": quality_mean,
                    "quality_std": quality_std,
                    "session_to_domain": session_to_domain,
                    "epoch": epoch + 1,
                    "validation_macro_f1": best_f1,
                },
                best_path,
            )
        else:
            stale_epochs += 1
        if stale_epochs >= int(training_config["early_stopping_patience"]):
            print(f"Early stopping en epoch {epoch + 1}")
            break

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = run_epoch(model, loaders["test"], device, loss_options)
    matrix = confusion_matrix(
        test_metrics["targets"],
        test_metrics["predictions"],
        labels=np.arange(len(class_names)),
    )
    wifi_matrix = confusion_matrix(
        test_metrics["targets"],
        test_metrics["wifi_predictions"],
        labels=np.arange(len(class_names)),
    )
    fiveg_matrix = confusion_matrix(
        test_metrics["targets"],
        test_metrics["fiveg_predictions"],
        labels=np.arange(len(class_names)),
    )
    report = {
        "best_epoch": checkpoint["epoch"],
        "validation_macro_f1": checkpoint["validation_macro_f1"],
        "test": serializable_metrics(test_metrics),
        "confusion_matrix": matrix.tolist(),
        "wifi_confusion_matrix": wifi_matrix.tolist(),
        "fiveg_confusion_matrix": fiveg_matrix.tolist(),
        "class_names": class_names,
        "use_quality_metadata": use_quality_metadata,
        "split": {
            "mode": split_mode,
            "train_indices": train.tolist(),
            "validation_indices": validation.tolist(),
            "test_indices": test.tolist(),
            "guard_gap_indices": sorted(
                set(range(len(arrays["labels"])))
                - set(train.tolist())
                - set(validation.tolist())
                - set(test.tolist())
            ),
            "train_groups": sorted(set(arrays["groups"][train].tolist())),
            "validation_groups": sorted(set(arrays["groups"][validation].tolist())),
            "test_groups": sorted(set(arrays["groups"][test].tolist())),
        },
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    with (args.output_dir / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=history[0].keys())
        writer.writeheader()
        writer.writerows(history)
    print(f"Modelo: {best_path}")
    print(f"Test macro-F1: {test_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
