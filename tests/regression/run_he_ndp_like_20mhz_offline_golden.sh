#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/../.."
    pwd
)"

cd "$ROOT_DIR"

CONFIG="configs/pipelines/he_ndp_like_20mhz_offline.json"
LOG="results/he_ndp_like/offline_20mhz/regression.log"
FEATURES="results/he_ndp_like/offline_20mhz/feature_frames.jsonl"
TRUTH="tests/golden/captures/he_ndp_like_20mhz_three_packets_truth.json"

mkdir -p "$(dirname "$LOG")"

rm -f "$LOG" "$FEATURES"

./build/cpp/offline_waveform_pipeline \
    --config "$CONFIG" \
    | tee "$LOG"

python3 \
    tests/regression/check_he_ndp_like_20mhz_offline.py \
    --log "$LOG" \
    --features "$FEATURES" \
    --truth "$TRUTH"
