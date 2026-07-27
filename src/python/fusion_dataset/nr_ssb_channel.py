#!/usr/bin/env python3
"""NR SS/PBCH reference generation and explainable LS channel estimation.

The implementation follows 3GPP TS 38.211 clauses 5.2.1, 7.4.1.4,
7.4.2 and 7.4.3.  It deliberately estimates the channel only from known
PSS, SSS and PBCH-DMRS resource elements.  Unknown PBCH data is never used
as if it were a pilot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


SSB_SUBCARRIERS = 240
SSB_SYMBOLS = 4
SYNC_LENGTH = 127
PBCH_DMRS_LENGTH = 144
PSS_START = 56
PSS_STOP = PSS_START + SYNC_LENGTH


@dataclass(frozen=True)
class SsbChannelEstimate:
    ncellid: int
    nid1: int
    nid2: int
    ibar_ssb: int
    sss_metric: float
    dmrs_metric_db: float
    reference_count: int
    reference_grid: np.ndarray
    reference_mask: np.ndarray
    channel: np.ndarray
    pss_ls: np.ndarray
    residual_power: float


def generate_nr_pss(nid2: int) -> np.ndarray:
    if nid2 not in (0, 1, 2):
        raise ValueError("NID2 must be 0, 1 or 2")
    x = np.zeros(127, dtype=np.int8)
    x[:7] = np.array([0, 1, 1, 0, 1, 1, 1], dtype=np.int8)
    for index in range(120):
        x[index + 7] = (x[index + 4] + x[index]) & 1
    n = np.arange(127)
    return (1 - 2 * x[(n + 43 * nid2) % 127]).astype(np.complex64)


def generate_nr_sss(ncellid: int) -> np.ndarray:
    if not 0 <= ncellid <= 1007:
        raise ValueError("NCellID must be between 0 and 1007")
    nid1, nid2 = divmod(ncellid, 3)
    x0 = np.zeros(127, dtype=np.int8)
    x1 = np.zeros(127, dtype=np.int8)
    x0[0] = 1
    x1[0] = 1
    for index in range(120):
        x0[index + 7] = (x0[index + 4] + x0[index]) & 1
        x1[index + 7] = (x1[index + 1] + x1[index]) & 1
    m0 = 15 * (nid1 // 112) + 5 * nid2
    m1 = nid1 % 112
    n = np.arange(127)
    sequence = (
        (1 - 2 * x0[(n + m0) % 127])
        * (1 - 2 * x1[(n + m1) % 127])
    )
    return sequence.astype(np.complex64)


def nr_gold_sequence(c_init: int, length: int) -> np.ndarray:
    if not 0 <= c_init < 2**31:
        raise ValueError("c_init must fit in 31 bits")
    if length < 0:
        raise ValueError("length must be non-negative")
    nc = 1600
    total = nc + length + 31
    x1 = np.zeros(total, dtype=np.uint8)
    x2 = np.zeros(total, dtype=np.uint8)
    x1[0] = 1
    for bit in range(31):
        x2[bit] = (c_init >> bit) & 1
    for index in range(total - 31):
        x1[index + 31] = x1[index + 3] ^ x1[index]
        x2[index + 31] = (
            x2[index + 3]
            ^ x2[index + 2]
            ^ x2[index + 1]
            ^ x2[index]
        )
    return x1[nc : nc + length] ^ x2[nc : nc + length]


def generate_pbch_dmrs(ncellid: int, ibar_ssb: int) -> np.ndarray:
    if not 0 <= ncellid <= 1007:
        raise ValueError("NCellID must be between 0 and 1007")
    if not 0 <= ibar_ssb <= 7:
        raise ValueError("ibar_SSB must be between 0 and 7")
    c_init = (
        (2**11) * (ibar_ssb + 1) * (ncellid // 4 + 1)
        + (2**6) * (ibar_ssb + 1)
        + (ncellid % 4)
    )
    bits = nr_gold_sequence(c_init, 2 * PBCH_DMRS_LENGTH)
    real = 1.0 - 2.0 * bits[0::2].astype(np.float32)
    imag = 1.0 - 2.0 * bits[1::2].astype(np.float32)
    return ((real + 1j * imag) / np.sqrt(2.0)).astype(np.complex64)


def pbch_dmrs_indices(ncellid: int) -> tuple[np.ndarray, np.ndarray]:
    """Return zero-based (subcarrier, symbol) indices in mapping order."""
    v = ncellid % 4
    full = np.arange(v, SSB_SUBCARRIERS, 4, dtype=np.int64)
    middle = np.concatenate(
        (
            np.arange(v, 48, 4, dtype=np.int64),
            np.arange(192 + v, SSB_SUBCARRIERS, 4, dtype=np.int64),
        )
    )
    subcarriers = np.concatenate((full, middle, full))
    symbols = np.concatenate(
        (
            np.full(full.size, 1, dtype=np.int64),
            np.full(middle.size, 2, dtype=np.int64),
            np.full(full.size, 3, dtype=np.int64),
        )
    )
    if subcarriers.size != PBCH_DMRS_LENGTH:
        raise AssertionError("PBCH-DMRS mapping must contain 144 RE")
    return subcarriers, symbols


def normalized_correlation(received: np.ndarray, reference: np.ndarray) -> float:
    received = np.asarray(received, dtype=np.complex128).reshape(-1)
    reference = np.asarray(reference, dtype=np.complex128).reshape(-1)
    denominator = np.linalg.norm(received) * np.linalg.norm(reference)
    if denominator <= np.finfo(np.float64).tiny:
        return 0.0
    return float(abs(np.vdot(reference, received)) / denominator)


def detect_ncellid(
    rx_grid_ssb: np.ndarray,
    nid2: int,
) -> tuple[int, float]:
    grid = _validate_grid(rx_grid_ssb)
    received = grid[PSS_START:PSS_STOP, 2]
    best_ncellid = nid2
    best_metric = -1.0
    for nid1 in range(336):
        ncellid = 3 * nid1 + nid2
        metric = normalized_correlation(received, generate_nr_sss(ncellid))
        if metric > best_metric:
            best_ncellid = ncellid
            best_metric = metric
    return best_ncellid, best_metric


def _smooth_complex(values: np.ndarray, width: int = 7) -> np.ndarray:
    values = np.asarray(values, dtype=np.complex128)
    if values.size < 3:
        return values.copy()
    width = min(width, values.size)
    if width % 2 == 0:
        width -= 1
    width = max(width, 1)
    kernel = np.ones(width, dtype=np.float64) / width
    pad = width // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _dmrs_candidate_metric(
    grid: np.ndarray,
    ncellid: int,
    ibar_ssb: int,
) -> float:
    subcarriers, symbols = pbch_dmrs_indices(ncellid)
    reference = generate_pbch_dmrs(ncellid, ibar_ssb)
    received = grid[subcarriers, symbols]
    ls = received / reference
    signal_power = 0.0
    residual_power = 0.0
    for symbol in (1, 2, 3):
        values = ls[symbols == symbol]
        smooth = _smooth_complex(values)
        signal_power += float(np.sum(np.abs(smooth) ** 2))
        residual_power += float(np.sum(np.abs(values - smooth) ** 2))
    tiny = np.finfo(np.float64).tiny
    return 10.0 * np.log10(max(signal_power, tiny) / max(residual_power, tiny))


def detect_ibar_ssb(
    rx_grid_ssb: np.ndarray,
    ncellid: int,
) -> tuple[int, float]:
    grid = _validate_grid(rx_grid_ssb)
    metrics = [
        _dmrs_candidate_metric(grid, ncellid, ibar)
        for ibar in range(8)
    ]
    best = int(np.argmax(metrics))
    return best, float(metrics[best])


def build_reference_grid(
    ncellid: int,
    ibar_ssb: int,
) -> tuple[np.ndarray, np.ndarray]:
    nid2 = ncellid % 3
    reference = np.zeros(
        (SSB_SUBCARRIERS, SSB_SYMBOLS),
        dtype=np.complex64,
    )
    mask = np.zeros(reference.shape, dtype=bool)
    sync_slice = slice(PSS_START, PSS_STOP)
    reference[sync_slice, 0] = generate_nr_pss(nid2)
    reference[sync_slice, 2] = generate_nr_sss(ncellid)
    mask[sync_slice, 0] = True
    mask[sync_slice, 2] = True
    subcarriers, symbols = pbch_dmrs_indices(ncellid)
    reference[subcarriers, symbols] = generate_pbch_dmrs(
        ncellid,
        ibar_ssb,
    )
    mask[subcarriers, symbols] = True
    return reference, mask


def _interpolate_complex_frequency(
    pilot_indices: np.ndarray,
    pilot_values: np.ndarray,
) -> np.ndarray:
    target = np.arange(SSB_SUBCARRIERS, dtype=np.float64)
    pilots = pilot_indices.astype(np.float64)
    real = np.interp(target, pilots, pilot_values.real)
    imag = np.interp(target, pilots, pilot_values.imag)
    return real + 1j * imag


def estimate_ssb_channel(
    rx_grid_ssb: np.ndarray,
    *,
    nid2: int,
    force_ncellid: int | None = None,
    force_ibar_ssb: int | None = None,
) -> SsbChannelEstimate:
    grid = _validate_grid(rx_grid_ssb)
    if force_ncellid is None:
        ncellid, sss_metric = detect_ncellid(grid, nid2)
    else:
        ncellid = int(force_ncellid)
        if ncellid % 3 != nid2:
            raise ValueError("forced NCellID is inconsistent with NID2")
        sss_metric = normalized_correlation(
            grid[PSS_START:PSS_STOP, 2],
            generate_nr_sss(ncellid),
        )
    if force_ibar_ssb is None:
        ibar_ssb, dmrs_metric_db = detect_ibar_ssb(grid, ncellid)
    else:
        ibar_ssb = int(force_ibar_ssb)
        dmrs_metric_db = _dmrs_candidate_metric(
            grid,
            ncellid,
            ibar_ssb,
        )
    reference, mask = build_reference_grid(ncellid, ibar_ssb)
    ls = np.zeros_like(grid, dtype=np.complex128)
    ls[mask] = grid[mask] / reference[mask]
    channel = np.empty_like(grid, dtype=np.complex128)
    for symbol in range(SSB_SYMBOLS):
        indices = np.flatnonzero(mask[:, symbol])
        values = ls[indices, symbol]
        channel[:, symbol] = _interpolate_complex_frequency(
            indices,
            values,
        )
        channel[:, symbol] = _smooth_complex(channel[:, symbol], width=5)
    residual = grid[mask] - channel[mask] * reference[mask]
    residual_power = float(np.mean(np.abs(residual) ** 2))
    pss_reference = reference[PSS_START:PSS_STOP, 0]
    pss_ls = grid[PSS_START:PSS_STOP, 0] / pss_reference
    return SsbChannelEstimate(
        ncellid=ncellid,
        nid1=ncellid // 3,
        nid2=nid2,
        ibar_ssb=ibar_ssb,
        sss_metric=float(sss_metric),
        dmrs_metric_db=float(dmrs_metric_db),
        reference_count=int(np.count_nonzero(mask)),
        reference_grid=reference,
        reference_mask=mask,
        channel=channel.astype(np.complex64),
        pss_ls=pss_ls.astype(np.complex64),
        residual_power=residual_power,
    )


def _validate_grid(rx_grid_ssb: np.ndarray) -> np.ndarray:
    grid = np.asarray(rx_grid_ssb, dtype=np.complex64)
    if grid.shape != (SSB_SUBCARRIERS, SSB_SYMBOLS):
        raise ValueError(
            "rxGridSSB must have shape "
            f"({SSB_SUBCARRIERS}, {SSB_SYMBOLS}), got {grid.shape}"
        )
    return grid
