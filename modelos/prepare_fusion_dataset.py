#!/usr/bin/env python3
"""Construye un NPZ reproducible a partir de parejas WiFi/5G explícitas.

No intenta emparejar los JSONL de ejemplo actuales: sus timestamps no comparten
dominio temporal. La tabla de parejas debe proceder del sincronizador o de una
asociación verificada durante la campaña.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_COLUMNS = {
    "label",
    "split_group",
    "wifi_jsonl",
    "wifi_line",
    "fiveg_jsonl",
    "fiveg_line",
    "delta_t_ms",
}
DEFAULT_CLASSES = ("empty", "P1", "P2", "P3", "P4", "P5")


class JsonlCache:
    def __init__(self) -> None:
        self._rows: dict[Path, list[dict[str, Any]]] = {}

    def get(self, path: Path, line_number: int) -> dict[str, Any]:
        if path not in self._rows:
            with path.open(encoding="utf-8") as handle:
                self._rows[path] = [json.loads(line) for line in handle if line.strip()]
        if line_number < 1 or line_number > len(self._rows[path]):
            raise ValueError(
                f"{path}: línea {line_number} fuera de 1..{len(self._rows[path])}"
            )
        return self._rows[path][line_number - 1]


def complex_array(row: dict[str, Any], expected: int, source: str) -> np.ndarray:
    values = row.get("complex_features")
    if not isinstance(values, list) or len(values) != expected:
        raise ValueError(
            f"{source}: se esperaban {expected} complejos y hay "
            f"{len(values) if isinstance(values, list) else 'ninguno'}"
        )
    return np.asarray(
        [[float(value["real"]), float(value["imag"])] for value in values],
        dtype=np.float32,
    )


def binary_complex_array(
    row: dict[str, Any],
    jsonl_path: Path,
    expected_shape: tuple[int, ...],
) -> tuple[np.ndarray, Path]:
    descriptor = row.get("hssb_binary")
    if not isinstance(descriptor, dict):
        raise ValueError(f"{jsonl_path}: falta el descriptor hssb_binary")
    if descriptor.get("dtype") != "complex64":
        raise ValueError(
            f"{jsonl_path}: dtype 5G incompatible {descriptor.get('dtype')!r}"
        )
    if tuple(descriptor.get("shape", ())) != expected_shape:
        raise ValueError(
            f"{jsonl_path}: shape binaria incompatible "
            f"{descriptor.get('shape')!r}"
        )
    if descriptor.get("flatten_order") != "C":
        raise ValueError(f"{jsonl_path}: el binario 5G no está en orden C")
    binary_path = Path(descriptor["path"])
    if descriptor.get("path_semantics") == "relative_to_jsonl_directory":
        binary_path = jsonl_path.parent / binary_path
    binary_path = binary_path.resolve()
    count = int(np.prod(expected_shape))
    offset = int(descriptor["byte_offset"])
    if offset < 0 or offset % np.dtype(np.complex64).itemsize:
        raise ValueError(f"{jsonl_path}: byte_offset inválido {offset}")
    with binary_path.open("rb") as source:
        source.seek(offset)
        values = np.fromfile(source, dtype=np.complex64, count=count)
    if values.size != count:
        raise ValueError(
            f"{binary_path}: se esperaban {count} complex64 desde {offset}, "
            f"leídos {values.size}"
        )
    values = values.reshape(expected_shape, order="C")
    return np.stack((values.real, values.imag), axis=-1).astype(np.float32), binary_path


def quality_vector(wifi: dict[str, Any], fiveg: dict[str, Any]) -> np.ndarray:
    wifi_meta = wifi.get("numeric_metadata", {})
    fiveg_meta = fiveg.get("numeric_metadata", {})
    # Se normaliza exclusivamente con estadísticas del train en train_fusion.py.
    return np.asarray(
        [
            wifi.get("snr_db", 0.0),
            wifi.get("cfo_hz", 0.0),
            wifi.get("power_dbfs", 0.0),
            wifi_meta.get("preamble_metric", 0.0),
            fiveg.get("cfo_hz", 0.0),
            fiveg_meta.get("pss_metric", 0.0),
            fiveg_meta.get("pbch_dmrs_metric_db", 0.0),
            fiveg_meta.get("timing_offset_samples", 0.0),
        ],
        dtype=np.float32,
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--classes", default=",".join(DEFAULT_CLASSES), help="Orden de clases"
    )
    parser.add_argument(
        "--max-delta-ms",
        type=float,
        default=60.0,
        help="Rechaza parejas más separadas; usar valor verificado por campaña",
    )
    args = parser.parse_args()

    classes = tuple(item.strip() for item in args.classes.split(",") if item.strip())
    class_to_id = {name: index for index, name in enumerate(classes)}
    manifest_dir = args.pairs_csv.resolve().parent
    cache = JsonlCache()
    records: list[dict[str, Any]] = []

    with args.pairs_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Faltan columnas en el CSV: {sorted(missing)}")
        for number, record in enumerate(reader, start=2):
            if record["label"] not in class_to_id:
                raise ValueError(f"Fila {number}: clase desconocida {record['label']!r}")
            delta = float(record["delta_t_ms"])
            if abs(delta) > args.max_delta_ms:
                raise ValueError(
                    f"Fila {number}: |delta_t_ms|={abs(delta):.3f} > "
                    f"{args.max_delta_ms:.3f}"
                )
            records.append(record)
    if not records:
        raise ValueError("El manifiesto no contiene parejas")

    wifi_values: list[np.ndarray] = []
    fiveg_values: list[np.ndarray] = []
    qualities: list[np.ndarray] = []
    labels: list[int] = []
    deltas: list[float] = []
    groups: list[str] = []
    sessions: list[str] = []
    days: list[str] = []
    people: list[str] = []
    source_rows: list[str] = []
    input_paths: set[Path] = set()

    for row_index, record in enumerate(records, start=2):
        wifi_path = (manifest_dir / record["wifi_jsonl"]).resolve()
        fiveg_path = (manifest_dir / record["fiveg_jsonl"]).resolve()
        input_paths.update((wifi_path, fiveg_path))
        wifi = cache.get(wifi_path, int(record["wifi_line"]))
        fiveg = cache.get(fiveg_path, int(record["fiveg_line"]))
        if wifi.get("waveform_type") not in (
            1,
            "wifi_beacon",
            "wifi_nonht_beacon",
        ):
            raise ValueError(f"Fila {row_index}: la entrada WiFi no es un beacon")
        if fiveg.get("valid") is False or fiveg.get("waveform_type") != "5g_ssb":
            raise ValueError(f"Fila {row_index}: la entrada 5G no es un SSB válido")
        shape = fiveg.get("feature_shape")
        if shape != [240, 4] or fiveg.get("feature_flatten_order") != "C":
            raise ValueError(
                f"Fila {row_index}: rejilla 5G incompatible, shape={shape}, "
                f"order={fiveg.get('feature_flatten_order')}"
            )

        wifi_values.append(complex_array(wifi, 52, str(wifi_path)))
        fiveg_array, fiveg_binary_path = binary_complex_array(
            fiveg,
            fiveg_path,
            (240, 4),
        )
        input_paths.add(fiveg_binary_path)
        fiveg_values.append(fiveg_array)
        qualities.append(quality_vector(wifi, fiveg))
        labels.append(class_to_id[record["label"]])
        deltas.append(float(record["delta_t_ms"]))
        groups.append(record["split_group"])
        sessions.append(record.get("session_id", record["split_group"]))
        days.append(record.get("day_id", ""))
        people.append(record.get("person_id", ""))
        source_rows.append(
            f"{wifi_path}:{record['wifi_line']}|{fiveg_path}:{record['fiveg_line']}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    provenance = {
        str(path): sha256(path) for path in sorted(input_paths, key=lambda p: str(p))
    }
    np.savez_compressed(
        args.output,
        wifi=np.stack(wifi_values),
        fiveg=np.stack(fiveg_values),
        quality=np.stack(qualities),
        labels=np.asarray(labels, dtype=np.int64),
        delta_t_ms=np.asarray(deltas, dtype=np.float32),
        groups=np.asarray(groups),
        sessions=np.asarray(sessions),
        days=np.asarray(days),
        people=np.asarray(people),
        source_rows=np.asarray(source_rows),
        class_names=np.asarray(classes),
        provenance_json=np.asarray(json.dumps(provenance, sort_keys=True)),
    )
    print(f"Dataset escrito: {args.output} ({len(labels)} parejas)")


if __name__ == "__main__":
    main()
