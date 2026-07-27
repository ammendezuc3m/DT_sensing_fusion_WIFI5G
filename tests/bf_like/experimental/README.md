# BF-like recovery experiments

These files are deliberately isolated from the production beacon and BF-like
pipelines. They are not referenced by CMake or by any campaign script.

## What has been validated

- `forced_timing_decode.cpp` bypasses packet detection when the expected
  sample offset is known. On the saved RF capture it recovered counters 0, 26,
  and 28 that the normal detector had missed. It did not fabricate CRC-valid
  output for collision-destroyed counters 7, 8, 10, and 11.
- `select_best_repetition.py` groups valid repetitions by experiment, session,
  transmitter, and packet counter, then selects the copy with the best
  BF-LTF SNR. It preserves exact JSONL/CF32 closure.
- Three RF repetitions of counters 0..29 produced 78 valid frames. The first
  two repetitions already covered all 30 counters. The selector generated a
  30-row JSONL and a 99,840-byte CF32 file with counters 0..29 exactly once.

## Experimental RX configuration

```bash
./build/cpp/online_waveform_pipeline \
  --config tests/bf_like/experimental/bf_like_golay52_rx_threshold070.json
```

Run the existing Golay52 TX command two or three times with the same
`experiment_id`, `session_id`, and counter range. No production TX source has
to be changed.

## Select the best valid copy

```bash
python3 tests/bf_like/experimental/select_best_repetition.py \
  --input-jsonl results/bf_like/golay52/experimental/repeated.jsonl \
  --input-cf32 results/bf_like/golay52/experimental/repeated_bf_ltf_csi.cf32 \
  --output-jsonl results/bf_like/golay52/experimental/recovered.jsonl \
  --output-cf32 results/bf_like/golay52/experimental/recovered_bf_ltf_csi.cf32 \
  --expected-counters 30
```

Do not interpret redundancy as reconstruction of a physically destroyed CSI
snapshot. It obtains another intact sounding with the same logical counter at
a nearby time and selects that observation.
