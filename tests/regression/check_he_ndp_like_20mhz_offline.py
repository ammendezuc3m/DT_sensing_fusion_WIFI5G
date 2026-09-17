#!/usr/bin/env python3

import argparse
import json
import math
import re
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Valida la regresión offline HE/NDP-like 20 MHz."
    )
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--truth", type=Path, required=True)
    return parser.parse_args()


def extract_stat(text: str, label: str) -> int:
    pattern = re.compile(
        rf"^{re.escape(label)}\s*:\s*(\d+)\s*$",
        re.MULTILINE,
    )
    match = pattern.search(text)
    if match is None:
        raise ValueError(f"No se encontró la estadística: {label}")
    return int(match.group(1))


def main() -> int:
    args = parse_args()

    for path in (args.log, args.features, args.truth):
        if not path.is_file():
            print(f"ERROR: no existe: {path}", file=sys.stderr)
            return 1

    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    log_text = args.log.read_text(
        encoding="utf-8",
        errors="replace",
    )

    expected_counters = truth["packet_counters"]
    expected_frames = len(expected_counters)
    expected_shape = truth["feature_shape"]
    expected_feature_count = math.prod(expected_shape)

    expected_stats = {
        "Candidatos": expected_frames,
        "Sincronizados": expected_frames,
        "Decodificados": expected_frames,
        "Rechazados": 0,
        "Publicados": expected_frames,
        "Frames escritos": expected_frames,
    }

    errors: list[str] = []

    for label, expected in expected_stats.items():
        try:
            actual = extract_stat(log_text, label)
        except ValueError as error:
            errors.append(str(error))
            continue

        if actual != expected:
            errors.append(
                f"{label}: esperado={expected}, obtenido={actual}"
            )

    frames = []

    for line_number, line in enumerate(
        args.features.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            frames.append(json.loads(line))
        except json.JSONDecodeError as error:
            errors.append(
                f"JSON inválido en línea {line_number}: {error}"
            )

    if len(frames) != expected_frames:
        errors.append(
            f"Frames JSONL: esperado={expected_frames}, "
            f"obtenido={len(frames)}"
        )

    counters = []

    for frame_index, frame in enumerate(frames):
        prefix = f"Frame {frame_index}"

        counters.append(frame.get("packet_counter"))

        expected_top_level = {
            "profile_name": truth["profile"],
            "experiment_id": truth["experiment_id"],
            "session_id": truth["session_id"],
            "transmitter_id": truth["transmitter_id"],
            "receiver_group_id": truth["receiver_group_id"],
            "feature_shape": expected_shape,
            "feature_name": "he_ltf_csi",
            "feature_dtype": "complex64",
        }

        for key, expected in expected_top_level.items():
            actual = frame.get(key)
            if actual != expected:
                errors.append(
                    f"{prefix}: {key}: "
                    f"esperado={expected!r}, obtenido={actual!r}"
                )

        features = frame.get("complex_features", [])

        if len(features) != expected_feature_count:
            errors.append(
                f"{prefix}: complex_features: "
                f"esperado={expected_feature_count}, "
                f"obtenido={len(features)}"
            )

        for feature_index, value in enumerate(features):
            try:
                real = float(value["real"])
                imag = float(value["imag"])
            except (KeyError, TypeError, ValueError):
                errors.append(
                    f"{prefix}: CSI {feature_index}: formato inválido"
                )
                continue

            if not math.isfinite(real) or not math.isfinite(imag):
                errors.append(
                    f"{prefix}: CSI {feature_index}: valor no finito"
                )

        payload = frame.get("payload")

        if not isinstance(payload, list):
            errors.append(
                f"{prefix}: payload no es una lista"
            )
        elif len(payload) != 27:
            errors.append(
                f"{prefix}: payload: esperado=27 bytes, "
                f"obtenido={len(payload)}"
            )
        elif payload[:4] != [65, 76, 66, 70]:
            errors.append(
                f"{prefix}: payload magic ALBF inválido"
            )

        numeric = frame.get("numeric_metadata", {})

        expected_numeric = {
            "num_he_ltf": 8.0,
            "he_ltf_tones": 122.0,
            "alb_control_bytes": 27.0,
            "alb_codeword_repetitions": 2.0,
            "packet_duration_samples": float(truth["packet_samples"]),
            "fcs_valid": 1.0,
        }

        for key, expected in expected_numeric.items():
            actual = numeric.get(key)
            if actual != expected:
                errors.append(
                    f"{prefix}: numeric_metadata.{key}: "
                    f"esperado={expected!r}, obtenido={actual!r}"
                )

        text = frame.get("text_metadata", {})

        expected_text = {
            "magic": "ALBF",
            "training_family": "he_ltf_2x_20mhz",
        }

        for key, expected in expected_text.items():
            actual = text.get(key)
            if actual != expected:
                errors.append(
                    f"{prefix}: text_metadata.{key}: "
                    f"esperado={expected!r}, obtenido={actual!r}"
                )

    if counters != expected_counters:
        errors.append(
            f"packet_counter: esperado={expected_counters}, "
            f"obtenido={counters}"
        )

    if errors:
        print("REGRESIÓN HE/NDP-LIKE 20 MHz FALLIDA")
        for error in errors:
            print(f"  - {error}")
        return 1

    print("REGRESIÓN HE/NDP-LIKE 20 MHz CORRECTA")
    print(f"Frames: {len(frames)}")
    print(f"Contadores: {counters}")
    print(f"CSI por frame: {expected_feature_count}")
    print(f"Shape: {expected_shape}")
    print(f"Perfil: {truth['profile']}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
