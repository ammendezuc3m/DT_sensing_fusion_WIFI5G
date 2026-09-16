#!/usr/bin/env python3
"""ALB HE NDP-like SISO sounding waveform at 40 MHz.

The training portion follows the HE 40 MHz numerology:

  L-STF | L-LTF | L-SIG | RL-SIG | HE-SIG-A | HE-STF |
  8 x 2x HE-LTF | ALB-DATA | Packet Extension

ALB-DATA is intentionally proprietary.  A strict NDP has no data field; this
small robust field is the experiment identity and packet counter used to reject
unrelated RF frames.  The legacy/HE field construction and the 2x HE-LTF
sequence follow IEEE 802.11-2020 clauses 17 and 27.  The implementation was
cross-checked against the MIT-licensed wifi7-eht-waveform-generator-python.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
import zlib

import numpy as np

try:
    from ..wifi_sensing.wifi_legacy_ofdm import convolutional_encode, scramble_bits
except ImportError:
    from wifi_sensing.wifi_legacy_ofdm import convolutional_encode, scramble_bits


SAMPLE_RATE = 40_000_000.0
FFT_SIZE = 512
PRE_HE_FFT_SAMPLES = 128
PRE_HE_CP_SAMPLES = 32
HE_LTF_FFT_SAMPLES = 256
HE_GI_SAMPLES = 64
NUM_HE_LTF = 8
ALB_DATA_SYMBOLS = 4
PACKET_EXTENSION_SAMPLES = 160
PROFILE_ID = 3
PROFILE_NAME = "alb_he_ndp_like_siso_40mhz_v1"
MAGIC = b"ALBF"
PROTOCOL_VERSION = 1
ALB_CONTROL_BYTES = 27
ALB_UNCODED_BITS = 242
ALB_CODED_BITS = 484
ALB_DIVERSITY_MULTIPLIER = 123

HE_LTF_INDICES = np.arange(-244, 245, 2, dtype=np.int32)
HE_LTF_VALUES = np.array([
    +1,-1,-1,-1,-1,-1,+1,+1,-1,-1,+1,-1,+1,-1,-1,-1,-1,-1,-1,+1,
    +1,+1,+1,-1,+1,-1,+1,+1,-1,-1,-1,-1,-1,+1,+1,-1,-1,+1,-1,+1,
    -1,+1,+1,+1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,+1,+1,+1,+1,+1,-1,
    +1,-1,-1,+1,-1,+1,-1,-1,+1,+1,+1,+1,+1,-1,-1,+1,+1,-1,+1,-1,
    +1,+1,+1,+1,+1,+1,-1,-1,-1,-1,+1,-1,+1,-1,-1,-1,-1,-1,-1,-1,
    +1,+1,-1,-1,+1,-1,+1,-1,+1,+1,+1,+1,+1,-1,-1,-1,-1,+1,-1,+1,
    -1,0,0,0,-1,-1,-1,-1,-1,+1,+1,-1,-1,+1,-1,+1,-1,-1,-1,-1,
    -1,-1,+1,-1,+1,+1,-1,+1,-1,+1,+1,+1,+1,+1,+1,+1,-1,-1,+1,+1,
    -1,+1,-1,+1,-1,-1,-1,-1,-1,+1,-1,+1,+1,-1,+1,-1,+1,+1,+1,+1,
    +1,+1,+1,-1,-1,+1,+1,-1,+1,-1,+1,-1,-1,-1,-1,-1,+1,+1,-1,-1,
    +1,-1,+1,-1,-1,-1,-1,-1,-1,+1,-1,+1,+1,-1,+1,-1,+1,+1,-1,-1,
    -1,-1,-1,+1,+1,-1,-1,+1,-1,+1,-1,+1,+1,+1,+1,+1,-1,+1,-1,-1,
    +1,-1,+1,-1,+1,
], dtype=np.float32)

if HE_LTF_VALUES.size != 245:
    raise RuntimeError(f"HE-LTF sequence length is {HE_LTF_VALUES.size}, expected 245")

HE_LTF_USED_MASK = HE_LTF_VALUES != 0
HE_LTF_USED_INDICES = HE_LTF_INDICES[HE_LTF_USED_MASK]
HE_LTF_USED_VALUES = HE_LTF_VALUES[HE_LTF_USED_MASK]
if HE_LTF_USED_INDICES.size != 242:
    raise RuntimeError("40 MHz 2x HE-LTF must contain 242 non-zero tones")

LTF_POLARITY = np.array([
    [1, 1, 1, -1, 1, 1, 1, -1],
], dtype=np.float32).reshape(-1)


def _bits_lsb(value: int, width: int) -> list[int]:
    return [(value >> i) & 1 for i in range(width)]


def _bytes_bits_lsb(data: bytes) -> list[int]:
    return [((byte >> bit) & 1) for byte in data for bit in range(8)]


def _bcc(bits: list[int]) -> np.ndarray:
    return np.asarray(convolutional_encode(bits), dtype=np.int8)


def _legacy_interleave(bits: np.ndarray) -> np.ndarray:
    if bits.size != 48:
        raise ValueError("legacy interleaver requires 48 bits")
    out = np.zeros(48, dtype=np.int8)
    for k in range(48):
        i = 3 * (k % 16) + k // 16
        out[i] = bits[k]
    return out


def _he_sig_interleave(bits: np.ndarray) -> np.ndarray:
    if bits.size != 52:
        raise ValueError("HE-SIG-A interleaver requires 52 bits")
    out = np.zeros(52, dtype=np.int8)
    for k in range(52):
        i = 4 * (k % 13) + k // 13
        out[i] = bits[k]
    return out


def _ifft(freq: np.ndarray) -> np.ndarray:
    return (np.fft.ifft(freq) * np.sqrt(freq.size)).astype(np.complex64)


_LTF53 = np.array([
    1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,1,1,-1,-1,1,1,-1,1,-1,1,1,1,1,
    0,1,-1,-1,1,1,-1,1,-1,1,-1,-1,-1,-1,-1,1,1,-1,-1,1,-1,1,-1,1,1,1,1
], dtype=np.float32)


def _pre_he_frequency(local_values: dict[int, complex]) -> np.ndarray:
    freq = np.zeros(FFT_SIZE, dtype=np.complex64)
    # 40 MHz comprises two 20 MHz replicas with K_Shift=[+32,-32] and
    # phase rotations [1,j]. A legacy tone maps to every fourth HE bin.
    for shift, gamma in ((32, 1.0 + 0j), (-32, 1j)):
        for k, value in local_values.items():
            freq[((k - shift) * 4) % FFT_SIZE] = gamma * value
    return freq


def generate_l_stf() -> np.ndarray:
    signs = {
        -24: 1+1j, -20: -1-1j, -16: 1+1j, -12: -1-1j,
        -8: -1-1j, -4: 1+1j, 4: -1-1j, 8: -1-1j,
        12: 1+1j, 16: 1+1j, 20: 1+1j, 24: 1+1j,
    }
    freq = _pre_he_frequency({k: v / np.sqrt(2.0) for k, v in signs.items()})
    freq /= np.sqrt(24.0)
    short = _ifft(freq)[:32]
    return np.tile(short, 10).astype(np.complex64)


def generate_l_ltf() -> np.ndarray:
    local = {k: complex(_LTF53[k + 26]) for k in range(-26, 27) if k != 0}
    freq = _pre_he_frequency(local) / np.sqrt(112.0)
    symbol = _ifft(freq)[:PRE_HE_FFT_SAMPLES]
    return np.concatenate([symbol[-64:], symbol, symbol]).astype(np.complex64)


def _legacy_sig_bits(length: int) -> list[int]:
    first = [1, 1, 0, 1, 0] + _bits_lsb(length, 12)
    return first + [sum(first) & 1] + [0] * 6


_LEGACY_DATA_SC = np.array(
    list(range(-26,-21))+list(range(-20,-7))+list(range(-6,0))+
    list(range(1,7))+list(range(8,21))+list(range(22,27)), dtype=np.int32)
_HE_SIG_DATA_SC = np.array(
    list(range(-28,-21))+list(range(-20,-7))+list(range(-6,0))+
    list(range(1,7))+list(range(8,21))+list(range(22,29)), dtype=np.int32)
_PILOT_SC = np.array([-21, -7, 7, 21], dtype=np.int32)
_PILOT_POLARITY = [1,1,1,1,-1,-1,-1,1,-1,-1,-1,-1,1,1,-1,1]


def _pre_he_symbol(bits: np.ndarray, data_sc: np.ndarray, pilot_index: int) -> np.ndarray:
    local: dict[int, complex] = {
        int(k): complex(2 * int(b) - 1) for k, b in zip(data_sc, bits)
    }
    p = _PILOT_POLARITY[pilot_index % len(_PILOT_POLARITY)]
    for k, value in zip(_PILOT_SC, (p, p, p, -p)):
        local[int(k)] = complex(value)
    freq = _pre_he_frequency(local) / np.sqrt(112.0)
    symbol = _ifft(freq)[:PRE_HE_FFT_SAMPLES]
    return np.concatenate([symbol[-PRE_HE_CP_SAMPLES:], symbol]).astype(np.complex64)


def generate_l_sig(length: int = 84) -> np.ndarray:
    return _pre_he_symbol(
        _legacy_interleave(_bcc(_legacy_sig_bits(length))), _LEGACY_DATA_SC, 0
    )


def generate_rl_sig(length: int = 84) -> np.ndarray:
    return _pre_he_symbol(
        _legacy_interleave(_bcc(_legacy_sig_bits(length))), _LEGACY_DATA_SC, 1
    )


def _crc4(bits: list[int]) -> list[int]:
    # HE-SIG-A CRC generator x^8+x^2+x+1, initial state all ones; the
    # transmitted four CRC bits are the complemented top four state bits.
    state = [1] * 8
    for bit in bits:
        feedback = int(bit) ^ state[7]
        state = [feedback, state[0] ^ feedback, state[1] ^ feedback] + state[2:7]
    return [1 ^ state[7-i] for i in range(4)]


def generate_he_sig_a() -> np.ndarray:
    # Fixed HE SU-like signalling: 40 MHz, one spatial stream, 2x HE-LTF,
    # 1.6 us GI. These bits describe the training portion; ALB-DATA remains
    # explicitly outside IEEE interoperability.
    a1 = (
        [1, 0, 0] + _bits_lsb(0, 4) + [0] + _bits_lsb(42, 6) + [1] +
        _bits_lsb(0, 4) + _bits_lsb(1, 2) + _bits_lsb(2, 2) + _bits_lsb(0, 3)
    )
    a2_info = _bits_lsb(127, 7) + [0,0,0,0] + _bits_lsb(0,2) + [0,1,0]
    if len(a1) != 26 or len(a2_info) != 16:
        raise RuntimeError("HE-SIG-A field construction error")
    a2 = a2_info + _crc4(a1 + a2_info) + [0] * 6
    encoded = _bcc(a1 + a2)
    fields = []
    for index in range(2):
        fields.append(_pre_he_symbol(
            _he_sig_interleave(encoded[index*52:(index+1)*52]),
            _HE_SIG_DATA_SC,
            2 + index,
        ))
    return np.concatenate(fields).astype(np.complex64)


def generate_he_stf() -> np.ndarray:
    m = np.array([-1,-1,-1,1,1,1,-1,1,1,1,-1,1,1,-1,1], dtype=np.float32)
    coeff = np.concatenate([m, [0], -m]).astype(np.complex64) * (1+1j)/np.sqrt(2)
    freq = np.zeros(FFT_SIZE, dtype=np.complex64)
    for k, value in zip(range(-240, 241, 16), coeff):
        freq[k % FFT_SIZE] = value
    freq /= np.sqrt(np.count_nonzero(freq))
    short = _ifft(freq)[:32]
    return np.tile(short, 5).astype(np.complex64)


def he_ltf_frequency_reference() -> np.ndarray:
    return HE_LTF_USED_VALUES.astype(np.complex64)


def generate_he_ltf() -> np.ndarray:
    freq = np.zeros(FFT_SIZE, dtype=np.complex64)
    for k, value in zip(HE_LTF_INDICES, HE_LTF_VALUES):
        freq[int(k) % FFT_SIZE] = complex(value)
    freq /= np.sqrt(HE_LTF_USED_INDICES.size)
    # 2x HE-LTF has a 6.4 us useful duration. Every populated FFT bin is
    # even, so the two 256-sample halves are identical.
    useful = _ifft(freq)[:HE_LTF_FFT_SAMPLES]
    symbols = []
    for polarity in LTF_POLARITY[:NUM_HE_LTF]:
        current = polarity * useful
        symbols.append(np.concatenate([current[-HE_GI_SAMPLES:], current]))
    return np.concatenate(symbols).astype(np.complex64)


def build_alb_control(
    *, experiment_id: int, session_id: int, transmitter_id: int,
    receiver_group_id: int, packet_counter: int,
) -> bytes:
    """Build the compact proprietary identity carried after the HE training."""
    body = struct.pack(
        "<4sBBBIIHHI",
        MAGIC, PROTOCOL_VERSION, PROFILE_ID, 0x01,
        experiment_id & 0xFFFFFFFF, session_id & 0xFFFFFFFF,
        transmitter_id & 0xFFFF, receiver_group_id & 0xFFFF,
        packet_counter & 0xFFFFFFFF,
    )
    control = body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)
    if len(control) != ALB_CONTROL_BYTES:
        raise RuntimeError("ALB control header length mismatch")
    return control


def _alb_data(control: bytes, scrambler_seed: int = 0x5D) -> np.ndarray:
    if len(control) != ALB_CONTROL_BYTES:
        raise ValueError(f"ALB control header must be {ALB_CONTROL_BYTES} bytes")
    bits = [0] * 16 + _bytes_bits_lsb(control) + [0] * 6
    bits.extend([0] * (ALB_UNCODED_BITS - len(bits)))
    scrambled = scramble_bits(bits, initial_state=scrambler_seed)
    tail_start = 16 + 8 * len(control)
    scrambled[tail_start:tail_start+6] = [0] * 6
    coded = _bcc(scrambled)
    if coded.size != ALB_CODED_BITS:
        raise RuntimeError("ALB-DATA coded length mismatch")
    # Send the rate-1/2 codeword twice. The second copy uses a coprime
    # permutation so a frequency-selective fade does not hit both replicas
    # of the same coded bit on the same tone.
    permutation = (
        np.arange(ALB_CODED_BITS, dtype=np.int32)
        * ALB_DIVERSITY_MULTIPLIER
    ) % ALB_CODED_BITS
    transmitted = np.concatenate([coded, coded[permutation]])
    output = []
    for symbol_index in range(ALB_DATA_SYMBOLS):
        freq = np.zeros(FFT_SIZE, dtype=np.complex64)
        block = transmitted[symbol_index*242:(symbol_index+1)*242]
        for k, bit in zip(HE_LTF_USED_INDICES, block):
            freq[int(k) % FFT_SIZE] = complex(2 * int(bit) - 1)
        freq /= np.sqrt(242.0)
        useful = _ifft(freq)[:HE_LTF_FFT_SAMPLES]
        output.append(np.concatenate([useful[-HE_GI_SAMPLES:], useful]))
    return np.concatenate(output).astype(np.complex64)


@dataclass(frozen=True)
class HeNdpLikePacket:
    waveform: np.ndarray
    mpdu: bytes


def build_he_ndp_like_waveform(
    *, experiment_id: int, session_id: int, transmitter_id: int,
    receiver_group_id: int, packet_counter: int,
) -> HeNdpLikePacket:
    control = build_alb_control(
        experiment_id=experiment_id,
        session_id=session_id,
        transmitter_id=transmitter_id,
        receiver_group_id=receiver_group_id,
        packet_counter=packet_counter,
    )
    fields = [
        generate_l_stf(), generate_l_ltf(), generate_l_sig(), generate_rl_sig(),
        generate_he_sig_a(), generate_he_stf(), generate_he_ltf(), _alb_data(control),
        np.zeros(PACKET_EXTENSION_SAMPLES, dtype=np.complex64),
    ]
    waveform = np.concatenate(fields).astype(np.complex64)
    if waveform.size != 5440:
        raise RuntimeError(f"waveform has {waveform.size} samples, expected 5440")
    return HeNdpLikePacket(waveform=waveform, mpdu=control)


def describe_layout() -> dict[str, object]:
    return {
        "profile": PROFILE_NAME,
        "sample_rate_hz": SAMPLE_RATE,
        "bandwidth_hz": 40_000_000,
        "fields": ["L-STF", "L-LTF", "L-SIG", "RL-SIG", "HE-SIG-A", "HE-STF", "HE-LTF[0..7]", "ALB-DATA", "Packet Extension"],
        "field_samples": [320, 320, 160, 160, 320, 160, 2560, 1280, 160],
        "packet_samples": 5440,
        "packet_duration_us": 136.0,
        "he_ltf_csi_shape": [8, 242],
        "alb_control_bytes": ALB_CONTROL_BYTES,
        "alb_codeword_repetitions": 2,
        "strict_ieee_ndp": False,
    }
