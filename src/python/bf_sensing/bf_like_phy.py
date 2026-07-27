#!/usr/bin/env python3
"""ALB BF-like Sounding v1 binary format and 20 MHz SISO waveform.

This is a proprietary WiFi-like sensing waveform. It deliberately implements
no NDPA/NDP negotiation, feedback report, codebook selection or real spatial
beamforming. Version 1 carries eight known BF-LTF symbols and a fixed binary
control block so that the receiver can publish all 8 x 52 channel estimates.
"""

from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from typing import Any

import numpy as np

try:
    from ..wifi_sensing.wifi_legacy_ofdm import (
        ACTIVE_SUBCARRIERS,
        SAMPLE_RATE,
        encode_data_symbols,
        encode_signal_symbol,
        generate_l_ltf,
        generate_l_stf,
        ofdm_symbol_from_carriers,
    )
except ImportError:
    from wifi_sensing.wifi_legacy_ofdm import (
        ACTIVE_SUBCARRIERS,
        SAMPLE_RATE,
        encode_data_symbols,
        encode_signal_symbol,
        generate_l_ltf,
        generate_l_stf,
        ofdm_symbol_from_carriers,
    )


PROTOCOL_VERSION = 1
PROFILE_ID = 1
PROFILE_NAME = "alb_bf_like_siso_20mhz_v1"
GOLAY52_PROFILE_ID = 2
GOLAY52_PROFILE_NAME = "alb_bf_like_golay52_siso_20mhz_v2"
GOLAY52_TRAINING_SEQUENCE_ID = 0x5201
FRAME_TYPE_SOUNDING = 1
BF_SIG_MAGIC = b"ABFS"
BF_DATA_MAGIC = b"ALBBFLK1"
BF_SIG_SIZE = 16
BF_DATA_SIZE = 108
NUM_BF_LTF = 8
NUM_ACTIVE_SUBCARRIERS = 52
BF_SIG_OFDM_SYMBOLS = 7
BF_STF_OFDM_SYMBOLS = 1
BF_DATA_OFDM_SYMBOLS = 37
TOTAL_POST_LSIG_SYMBOLS = (
    BF_SIG_OFDM_SYMBOLS + BF_STF_OFDM_SYMBOLS + NUM_BF_LTF + BF_DATA_OFDM_SYMBOLS
)
LSIG_VIRTUAL_LENGTH_BYTES = 154
DEFAULT_PERIOD_US = 100_000
DEFAULT_GUARD_SAMPLES = 160
SCRAMBLER_SEED = 0x5D

# Primitive binary Golay complementary pair of length 26.  The length-52
# pair is obtained with the standard concatenation construction
# A52=[A26,B26], B52=[A26,-B26].  Its summed aperiodic autocorrelation is
# exactly 104 at zero lag and zero at every non-zero lag.
_GOLAY_A26 = np.array(
    [
        1, 1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1, -1,
        1, -1, -1, 1, -1, 1, 1, 1, -1, -1, 1, 1, 1,
    ],
    dtype=np.float32,
)
_GOLAY_B26 = np.array(
    [
        1, 1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1, 1,
        1, 1, 1, -1, 1, -1, -1, -1, 1, 1, -1, -1, -1,
    ],
    dtype=np.float32,
)


def crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _check_unsigned(name: str, value: int, bits: int) -> int:
    value = int(value)
    if not 0 <= value < (1 << bits):
        raise ValueError(f"{name} must fit in uint{bits}")
    return value


def _check_signed(name: str, value: int, bits: int) -> int:
    value = int(value)
    minimum = -(1 << (bits - 1))
    maximum = (1 << (bits - 1)) - 1
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must fit in int{bits}")
    return value


@dataclass(frozen=True)
class BfSig:
    protocol_version: int = PROTOCOL_VERSION
    profile_id: int = PROFILE_ID
    frame_type: int = FRAME_TYPE_SOUNDING
    flags: int = 0
    num_tx_antennas: int = 1
    num_rx_antennas_expected: int = 1
    num_spatial_streams: int = 1
    num_bf_ltf: int = NUM_BF_LTF
    training_sequence_id: int = 1
    bf_data_length_bytes: int = BF_DATA_SIZE

    def pack(self) -> bytes:
        return struct.pack(
            "<4sBBBBBBBBHH",
            BF_SIG_MAGIC,
            _check_unsigned("protocol_version", self.protocol_version, 8),
            _check_unsigned("profile_id", self.profile_id, 8),
            _check_unsigned("frame_type", self.frame_type, 8),
            _check_unsigned("flags", self.flags, 8),
            _check_unsigned("num_tx_antennas", self.num_tx_antennas, 8),
            _check_unsigned(
                "num_rx_antennas_expected", self.num_rx_antennas_expected, 8
            ),
            _check_unsigned("num_spatial_streams", self.num_spatial_streams, 8),
            _check_unsigned("num_bf_ltf", self.num_bf_ltf, 8),
            _check_unsigned("training_sequence_id", self.training_sequence_id, 16),
            _check_unsigned("bf_data_length_bytes", self.bf_data_length_bytes, 16),
        )

    @classmethod
    def unpack(cls, data: bytes) -> "BfSig":
        if len(data) != BF_SIG_SIZE:
            raise ValueError(f"BF-SIG must contain {BF_SIG_SIZE} bytes")
        values = struct.unpack("<4sBBBBBBBBHH", data)
        if values[0] != BF_SIG_MAGIC:
            raise ValueError("Invalid BF-SIG magic")
        return cls(*values[1:])


@dataclass(frozen=True)
class BfData:
    experiment_id: int
    session_id: int
    transmitter_id: int
    receiver_group_id: int
    packet_counter: int
    burst_id: int = 0
    sounding_index: int = 0
    beam_id: int = 0
    codebook_id: int = 0
    antenna_mask: int = 1
    num_tx_antennas: int = 1
    num_spatial_streams: int = 1
    num_bf_ltf: int = NUM_BF_LTF
    training_sequence_id: int = 1
    training_seed: int = 1
    center_frequency_hz: int = 2_462_000_000
    sample_rate_hz: int = int(SAMPLE_RATE)
    bandwidth_hz: int = 20_000_000
    tx_gain_db_x100: int = 0
    tx_channel: int = 0
    tx_antenna_id: int = 0
    frame_period_us: int = DEFAULT_PERIOD_US
    tx_timestamp_ns: int = 0
    scheduled_tx_time_ns: int = 0
    flags: int = 0

    def pack(self) -> bytes:
        output = bytearray(BF_DATA_SIZE)
        struct.pack_into("<8s", output, 0, BF_DATA_MAGIC)
        struct.pack_into("<B", output, 8, PROTOCOL_VERSION)
        struct.pack_into("<B", output, 9, FRAME_TYPE_SOUNDING)
        struct.pack_into("<H", output, 10, BF_DATA_SIZE)
        struct.pack_into("<I", output, 12, _check_unsigned("flags", self.flags, 32))
        struct.pack_into(
            "<IIHHQIHHHHBBBBHHIQIIhBBIQQ",
            output,
            16,
            _check_unsigned("experiment_id", self.experiment_id, 32),
            _check_unsigned("session_id", self.session_id, 32),
            _check_unsigned("transmitter_id", self.transmitter_id, 16),
            _check_unsigned("receiver_group_id", self.receiver_group_id, 16),
            _check_unsigned("packet_counter", self.packet_counter, 64),
            _check_unsigned("burst_id", self.burst_id, 32),
            _check_unsigned("sounding_index", self.sounding_index, 16),
            _check_unsigned("beam_id", self.beam_id, 16),
            _check_unsigned("codebook_id", self.codebook_id, 16),
            _check_unsigned("antenna_mask", self.antenna_mask, 16),
            _check_unsigned("num_tx_antennas", self.num_tx_antennas, 8),
            _check_unsigned("num_spatial_streams", self.num_spatial_streams, 8),
            _check_unsigned("num_bf_ltf", self.num_bf_ltf, 8),
            0,
            _check_unsigned("training_sequence_id", self.training_sequence_id, 16),
            0,
            _check_unsigned("training_seed", self.training_seed, 32),
            _check_unsigned("center_frequency_hz", self.center_frequency_hz, 64),
            _check_unsigned("sample_rate_hz", self.sample_rate_hz, 32),
            _check_unsigned("bandwidth_hz", self.bandwidth_hz, 32),
            _check_signed("tx_gain_db_x100", self.tx_gain_db_x100, 16),
            _check_unsigned("tx_channel", self.tx_channel, 8),
            _check_unsigned("tx_antenna_id", self.tx_antenna_id, 8),
            _check_unsigned("frame_period_us", self.frame_period_us, 32),
            _check_unsigned("tx_timestamp_ns", self.tx_timestamp_ns, 64),
            _check_unsigned("scheduled_tx_time_ns", self.scheduled_tx_time_ns, 64),
        )
        struct.pack_into("<I", output, 100, crc32(bytes(output[:100])))
        struct.pack_into("<I", output, 104, crc32(bytes(output[:104])))
        return bytes(output)

    @classmethod
    def unpack(cls, data: bytes) -> dict[str, Any]:
        if len(data) != BF_DATA_SIZE:
            raise ValueError(f"BF-DATA must contain {BF_DATA_SIZE} bytes")
        if data[:8] != BF_DATA_MAGIC:
            raise ValueError("Invalid BF-DATA magic")
        if struct.unpack_from("<H", data, 10)[0] != BF_DATA_SIZE:
            raise ValueError("Invalid BF-DATA header length")
        header_crc = struct.unpack_from("<I", data, 100)[0]
        frame_fcs = struct.unpack_from("<I", data, 104)[0]
        if header_crc != crc32(data[:100]):
            raise ValueError("Invalid BF-DATA header CRC32")
        if frame_fcs != crc32(data[:104]):
            raise ValueError("Invalid BF-DATA FCS32")
        return {
            "magic": data[:8].decode("ascii"),
            "protocol_version": data[8],
            "frame_type": data[9],
            "header_length_bytes": struct.unpack_from("<H", data, 10)[0],
            "flags": struct.unpack_from("<I", data, 12)[0],
            "experiment_id": struct.unpack_from("<I", data, 16)[0],
            "session_id": struct.unpack_from("<I", data, 20)[0],
            "transmitter_id": struct.unpack_from("<H", data, 24)[0],
            "receiver_group_id": struct.unpack_from("<H", data, 26)[0],
            "packet_counter": struct.unpack_from("<Q", data, 28)[0],
            "burst_id": struct.unpack_from("<I", data, 36)[0],
            "sounding_index": struct.unpack_from("<H", data, 40)[0],
            "beam_id": struct.unpack_from("<H", data, 42)[0],
            "codebook_id": struct.unpack_from("<H", data, 44)[0],
            "antenna_mask": struct.unpack_from("<H", data, 46)[0],
            "num_tx_antennas": data[48],
            "num_spatial_streams": data[49],
            "num_bf_ltf": data[50],
            "training_sequence_id": struct.unpack_from("<H", data, 52)[0],
            "training_seed": struct.unpack_from("<I", data, 56)[0],
            "center_frequency_hz": struct.unpack_from("<Q", data, 60)[0],
            "sample_rate_hz": struct.unpack_from("<I", data, 68)[0],
            "bandwidth_hz": struct.unpack_from("<I", data, 72)[0],
            "tx_gain_db_x100": struct.unpack_from("<h", data, 76)[0],
            "tx_channel": data[78],
            "tx_antenna_id": data[79],
            "frame_period_us": struct.unpack_from("<I", data, 80)[0],
            "tx_timestamp_ns": struct.unpack_from("<Q", data, 84)[0],
            "scheduled_tx_time_ns": struct.unpack_from("<Q", data, 92)[0],
            "header_crc32": header_crc,
            "frame_fcs32": frame_fcs,
            "header_crc_valid": True,
            "frame_fcs_valid": True,
        }


def training_bpsk_values(training_sequence_id: int, count: int) -> np.ndarray:
    """Deterministic 16-bit LFSR shared verbatim by TX and C++ RX."""
    state = _check_unsigned("training_sequence_id", training_sequence_id, 16)
    if state == 0:
        raise ValueError("training_sequence_id must be non-zero")
    output = np.empty(count, dtype=np.float32)
    for index in range(count):
        feedback = ((state >> 0) ^ (state >> 2) ^ (state >> 3) ^ (state >> 5)) & 1
        state = ((state >> 1) | (feedback << 15)) & 0xFFFF
        output[index] = 1.0 if state & 1 else -1.0
    return output


def golay52_pair() -> tuple[np.ndarray, np.ndarray]:
    """Return the exact binary complementary pair mapped by profile v2."""
    ga = np.concatenate((_GOLAY_A26, _GOLAY_B26)).astype(np.float32)
    gb = np.concatenate((_GOLAY_A26, -_GOLAY_B26)).astype(np.float32)
    return ga, gb


def bf_ltf_subcarrier_values(
    profile_id: int,
    training_sequence_id: int,
    symbol_index: int,
) -> np.ndarray:
    """Known frequency-domain values for one 52-subcarrier BF-LTF symbol."""
    if not 0 <= int(symbol_index) < NUM_BF_LTF:
        raise ValueError(f"symbol_index must be in [0,{NUM_BF_LTF - 1}]")
    if int(profile_id) == PROFILE_ID:
        all_values = training_bpsk_values(
            training_sequence_id,
            (int(symbol_index) + 1) * NUM_ACTIVE_SUBCARRIERS,
        )
        return all_values[-NUM_ACTIVE_SUBCARRIERS:]
    if int(profile_id) == GOLAY52_PROFILE_ID:
        if int(training_sequence_id) != GOLAY52_TRAINING_SEQUENCE_ID:
            raise ValueError(
                "Golay52 profile requires training_sequence_id=0x5201"
            )
        ga, gb = golay52_pair()
        return ga if int(symbol_index) % 2 == 0 else gb
    raise ValueError(f"Unsupported BF-like profile_id: {profile_id}")


def _known_ofdm_symbol(
    training_sequence_id: int,
    symbol_index: int,
    *,
    profile_id: int = PROFILE_ID,
) -> np.ndarray:
    values = bf_ltf_subcarrier_values(
        profile_id,
        training_sequence_id,
        symbol_index,
    )
    carriers = {
        int(subcarrier): complex(value)
        for subcarrier, value in zip(ACTIVE_SUBCARRIERS, values)
    }
    return ofdm_symbol_from_carriers(carriers, add_cp=True)


def build_bf_like_waveform(
    bf_data: BfData,
    *,
    num_bf_ltf: int = NUM_BF_LTF,
    training_sequence_id: int = 1,
    profile_id: int = PROFILE_ID,
    guard_samples: int = DEFAULT_GUARD_SAMPLES,
    scrambler_seed: int = SCRAMBLER_SEED,
) -> tuple[np.ndarray, bytes, bytes]:
    if num_bf_ltf != NUM_BF_LTF:
        raise ValueError("ALB BF-like v1 requires exactly 8 BF-LTF symbols")
    if bf_data.num_bf_ltf != num_bf_ltf:
        raise ValueError("BF-DATA num_bf_ltf does not match the waveform")
    if bf_data.training_sequence_id != training_sequence_id:
        raise ValueError("BF-DATA training_sequence_id does not match the waveform")
    if profile_id not in (PROFILE_ID, GOLAY52_PROFILE_ID):
        raise ValueError(f"Unsupported BF-like profile_id: {profile_id}")
    if (
        profile_id == GOLAY52_PROFILE_ID
        and training_sequence_id != GOLAY52_TRAINING_SEQUENCE_ID
    ):
        raise ValueError("Golay52 profile requires training_sequence_id=0x5201")
    if guard_samples < 0:
        raise ValueError("guard_samples cannot be negative")

    bf_sig = BfSig(
        profile_id=profile_id,
        flags=bf_data.flags & 0xFF,
        num_bf_ltf=num_bf_ltf,
        training_sequence_id=training_sequence_id,
    ).pack()
    packed_data = bf_data.pack()
    bf_sig_symbols = encode_data_symbols(bf_sig, scrambler_state=scrambler_seed)
    bf_data_symbols = encode_data_symbols(packed_data, scrambler_state=scrambler_seed)
    if len(bf_sig_symbols) != BF_SIG_OFDM_SYMBOLS * 80:
        raise RuntimeError("Unexpected encoded BF-SIG duration")
    if len(bf_data_symbols) != BF_DATA_OFDM_SYMBOLS * 80:
        raise RuntimeError("Unexpected encoded BF-DATA duration")

    bf_stf = _known_ofdm_symbol(0xB57F, 0, profile_id=PROFILE_ID)
    bf_ltf = np.concatenate(
        [
            _known_ofdm_symbol(
                training_sequence_id,
                index,
                profile_id=profile_id,
            )
            for index in range(num_bf_ltf)
        ]
    )
    guard = np.zeros(guard_samples, dtype=np.complex64)
    waveform = np.concatenate(
        (
            guard,
            generate_l_stf(),
            generate_l_ltf(),
            encode_signal_symbol(LSIG_VIRTUAL_LENGTH_BYTES),
            bf_sig_symbols,
            bf_stf,
            bf_ltf,
            bf_data_symbols,
            guard,
        )
    ).astype(np.complex64)
    return waveform, bf_sig, packed_data


def describe_layout(profile_id: int = PROFILE_ID) -> dict[str, int | str]:
    profile_name = (
        GOLAY52_PROFILE_NAME
        if int(profile_id) == GOLAY52_PROFILE_ID
        else PROFILE_NAME
    )
    return {
        "profile_id": int(profile_id),
        "profile_name": profile_name,
        "bf_sig_bytes": BF_SIG_SIZE,
        "bf_sig_ofdm_symbols": BF_SIG_OFDM_SYMBOLS,
        "bf_stf_ofdm_symbols": BF_STF_OFDM_SYMBOLS,
        "num_bf_ltf": NUM_BF_LTF,
        "bf_data_bytes": BF_DATA_SIZE,
        "bf_data_ofdm_symbols": BF_DATA_OFDM_SYMBOLS,
        "post_lsig_ofdm_symbols": TOTAL_POST_LSIG_SYMBOLS,
        "lsig_virtual_length_bytes": LSIG_VIRTUAL_LENGTH_BYTES,
        "feature_shape": "8x52",
    }
