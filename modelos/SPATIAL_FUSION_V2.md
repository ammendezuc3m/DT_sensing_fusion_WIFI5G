# Spatial fusion v2

## Objective

Predict the occupied cell from one WiFi channel estimate and one 5G SSB channel
estimate. The network must learn spatial propagation, not capture time, receiver
state or oscillator fingerprints.

## Inputs visible to the network

- WiFi CSI: 52 complex coefficients.
- 5G H_SSB: 240 subcarriers x 4 OFDM symbols, complex.
- Modality availability, only for modality dropout and missing-input handling.

The following values may remain in manifests for audit, but are never passed to
the spatial model:

- CFO, SNR, received power and detector metrics.
- Packet counters, timestamps and capture order.
- WiFi/5G pairing delta.
- Timing offsets, hostnames, radio serials and run identifiers.

## Fixed physical canonicalization

Each modality is transformed before the learned encoder:

1. Convert real/imaginary values into log-magnitude and unit phase.
2. Normalize log-magnitude inside each frame, removing absolute gain.
3. Remove common phase.
4. Estimate and remove linear phase slope across frequency, reducing sensitivity
   to residual timing.
5. For H_SSB, remove the common phase of each OFDM symbol, reducing sensitivity
   to capture start and residual CFO while preserving frequency-selective
   multipath structure.

## Architecture

- WiFi encoder:
  - 1D convolutional stem over 52 subcarriers.
  - Two residual depthwise convolutional blocks.
  - Two Transformer encoder layers with a learned CLS token.
- 5G encoder:
  - 2D convolutional stem over 240 x 4 H_SSB.
  - Residual depthwise convolution.
  - Patch projection and two Transformer encoder layers.
- Fusion:
  - CLS, WiFi and 5G tokens only.
  - Two Transformer fusion layers.
  - No metadata token and no metadata-derived reliability gate.
- Outputs:
  - Fused cell classifier.
  - WiFi-only and 5G-only auxiliary classifiers.
  - Auxiliary coordinate regressor.
  - Normalized embedding for supervised contrastive learning.

## Robustness

Training augmentation independently applies:

- Arbitrary common phase.
- Random linear phase slope across subcarriers.
- Per-symbol phase offsets for 5G.
- Small gain and smooth frequency-response perturbations.
- Complex Gaussian noise.
- Contiguous frequency masking.
- Modality dropout.

The objective combines classification, auxiliary modality classification,
coordinate regression and supervised contrastive loss. AdamW, weight decay,
dropout, label smoothing, gradient clipping, learning-rate reduction and early
stopping remain enabled.

## Mandatory dataset protocol

- Randomize the physical order in which cells are recorded.
- Capture at least three independent sessions per cell; five or more are
  recommended.
- A session must belong to exactly one cell.
- Train, validation and test contain disjoint complete sessions.
- Never split packets from one capture across different partitions.
- Keep at least one later session per cell as a final untouched online-style
  test.
- Use the same WiFi/5G pairing policy for dataset construction and deployment.
- Report results per session, not only per packet.

The training command must fail if a class has fewer than three independent
session groups.

## Acceptance criteria

The model is not accepted from a packet-level score on known sessions. It must:

- Generalize to complete unseen sessions.
- Retain useful WiFi-only and 5G-only performance.
- Avoid a large drop when capture order, oscillator state or time of day change.
- Produce an explicit confusion matrix for the held-out sessions.
- Be evaluated later on a capture performed after training.
