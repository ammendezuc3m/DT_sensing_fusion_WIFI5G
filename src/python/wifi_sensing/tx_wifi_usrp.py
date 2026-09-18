#!/usr/bin/env python3
"""
Generic WiFi waveform transmitter for UHD-compatible USRPs.

Current mode:
  --mode beacon   / --beacon

Reserved mode:
  --mode bf       / --bf

Design:
  packet builder -> complex baseband waveform -> common UHD TX engine

Beacon defaults:
  - 802.11 legacy OFDM, 20 MHz
  - 6 Mb/s, BPSK 1/2 (implemented by wifi_legacy_ofdm.make_beacon_waveform)
  - Beacon interval = 100 TU = 102.4 ms
  - Vendor-specific IE for unambiguous experiment identification
  - RF frequency and advertised WiFi channel must agree

Important:
  The existing make_beacon_waveform() must support either:
      extra_ies=[bytes(...)]
  or:
      vendor_ie=bytes(...)
  so that the vendor-specific IE is inserted before the FCS is calculated.
  This transmitter checks the function signature and fails fast if the helper
  has not yet been extended.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import inspect
import json
import math
import os
import queue
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

try:
    import uhd
except ImportError:
    uhd = None

try:
    from .wifi_legacy_ofdm import SAMPLE_RATE, make_beacon_waveform
except ImportError:
    from wifi_legacy_ofdm import SAMPLE_RATE, make_beacon_waveform

try:
    from ..bf_sensing.bf_like_phy import (
        BfData,
        GOLAY52_PROFILE_ID,
        GOLAY52_PROFILE_NAME,
        GOLAY52_TRAINING_SEQUENCE_ID,
        NUM_BF_LTF,
        PROFILE_ID as BF_PROFILE_ID,
        PROFILE_NAME as BF_PROFILE_NAME,
        build_bf_like_waveform,
        describe_layout as describe_bf_layout,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bf_sensing.bf_like_phy import (
        BfData,
        GOLAY52_PROFILE_ID,
        GOLAY52_PROFILE_NAME,
        GOLAY52_TRAINING_SEQUENCE_ID,
        NUM_BF_LTF,
        PROFILE_ID as BF_PROFILE_ID,
        PROFILE_NAME as BF_PROFILE_NAME,
        build_bf_like_waveform,
        describe_layout as describe_bf_layout,
    )

try:
    from ..bf_sensing.he_ndp_like_phy import (
        NUM_HE_LTF,
        PROFILE_ID as HE_NDP_LIKE_PROFILE_ID,
        PROFILE_NAME as HE_NDP_LIKE_PROFILE_NAME,
        SAMPLE_RATE as HE_NDP_LIKE_SAMPLE_RATE,
        build_he_ndp_like_waveform,
        describe_layout as describe_he_ndp_like_layout,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from bf_sensing.he_ndp_like_phy import (
        NUM_HE_LTF,
        PROFILE_ID as HE_NDP_LIKE_PROFILE_ID,
        PROFILE_NAME as HE_NDP_LIKE_PROFILE_NAME,
        SAMPLE_RATE as HE_NDP_LIKE_SAMPLE_RATE,
        build_he_ndp_like_waveform,
        describe_layout as describe_he_ndp_like_layout,
    )

try:
    from ..bf_sensing import he_ndp_like_phy_20mhz as he_ndp_like_phy_20
except ImportError:
    from bf_sensing import he_ndp_like_phy_20mhz as he_ndp_like_phy_20


WIFI_24_GHZ_CHANNELS_HZ = {
    ch: int(2.412e9 + (ch - 1) * 5e6)
    for ch in range(1, 14)
}
WIFI_24_GHZ_CHANNELS_HZ[14] = int(2.484e9)

TU_SECONDS = 1024e-6
DEFAULT_BEACON_INTERVAL_TU = 100
DEFAULT_SAMPLE_RATE = 20e6


def utc_now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=path.parent,
        delete=False,
        prefix=path.name + ".",
        suffix=".tmp",
    ) as tmp:
        json.dump(payload, tmp, indent=2, sort_keys=True)
        tmp.write("\n")
        tmp_path = Path(tmp.name)

    os.replace(tmp_path, path)


def parse_hex_bytes(value: str, expected_len: int | None = None) -> bytes:
    normalized = value.replace(":", "").replace("-", "").replace(" ", "")
    if len(normalized) % 2:
        raise argparse.ArgumentTypeError("Hex value must contain a whole number of bytes.")
    try:
        data = bytes.fromhex(normalized)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid hex value: {value}") from exc

    if expected_len is not None and len(data) != expected_len:
        raise argparse.ArgumentTypeError(
            f"Expected exactly {expected_len} bytes, got {len(data)}."
        )
    return data


def validate_mac_address(value: str) -> str:
    parts = value.split(":")
    if len(parts) != 6:
        raise argparse.ArgumentTypeError("MAC address must have 6 colon-separated bytes.")
    try:
        octets = [int(part, 16) for part in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Invalid MAC address.") from exc
    if any(not 0 <= octet <= 255 for octet in octets):
        raise argparse.ArgumentTypeError("Invalid MAC address.")
    return ":".join(f"{octet:02x}" for octet in octets)


def expected_freq_for_channel(channel: int) -> int:
    try:
        return WIFI_24_GHZ_CHANNELS_HZ[channel]
    except KeyError as exc:
        raise ValueError("Only 2.4 GHz WiFi channels 1..14 are supported here.") from exc


def validate_rf_channel_consistency(freq_hz: float, wifi_channel: int, tolerance_hz: float = 1.0) -> None:
    expected = expected_freq_for_channel(wifi_channel)
    error = abs(float(freq_hz) - float(expected))
    if error > tolerance_hz:
        raise SystemExit(
            "RF/channel inconsistency:\n"
            f"  --freq         = {freq_hz / 1e6:.3f} MHz\n"
            f"  --wifi-channel = {wifi_channel}\n"
            f"  expected       = {expected / 1e6:.3f} MHz\n"
            "Set both values consistently."
        )


def build_vendor_specific_ie(
    oui: bytes,
    vendor_type: int,
    magic: bytes,
    version: int,
    transmitter_id: int,
    experiment_id: int,
    packet_counter: int,
) -> bytes:
    """
    Build a complete IEEE 802.11 Vendor Specific IE:

      Element ID = 221 (0xDD)
      Length
      OUI[3]
      Vendor type[1]
      Magic[8]
      Version[1]
      Transmitter ID[2]
      Experiment ID[2]
      Packet counter[4]

    Total payload length = 21 bytes.
    """
    if len(oui) != 3:
        raise ValueError("OUI must be exactly 3 bytes.")
    if len(magic) > 8:
        raise ValueError("Magic must contain at most 8 bytes.")
    if not 0 <= vendor_type <= 255:
        raise ValueError("vendor_type must fit in uint8.")
    if not 0 <= version <= 255:
        raise ValueError("version must fit in uint8.")
    if not 0 <= transmitter_id <= 0xFFFF:
        raise ValueError("transmitter_id must fit in uint16.")
    if not 0 <= experiment_id <= 0xFFFF:
        raise ValueError("experiment_id must fit in uint16.")
    if not 0 <= packet_counter <= 0xFFFFFFFF:
        raise ValueError("packet_counter must fit in uint32.")

    magic_padded = magic.ljust(8, b"\x00")

    payload = (
        oui
        + bytes([vendor_type])
        + magic_padded
        + bytes([version])
        + transmitter_id.to_bytes(2, "big")
        + experiment_id.to_bytes(2, "big")
        + packet_counter.to_bytes(4, "big")
    )

    if len(payload) > 255:
        raise ValueError("Vendor IE payload exceeds 255 bytes.")

    return bytes([221, len(payload)]) + payload


@dataclass(frozen=True)
class BuiltPacket:
    waveform: np.ndarray
    mpdu: bytes
    metadata: dict[str, Any]


class PacketBuilder(ABC):
    mode_name: str

    @property
    @abstractmethod
    def nominal_period_s(self) -> float:
        raise NotImplementedError

    @abstractmethod
    def build(self, packet_index: int) -> BuiltPacket:
        raise NotImplementedError

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        raise NotImplementedError


class BeaconPacketBuilder(PacketBuilder):
    mode_name = "beacon"

    def __init__(
        self,
        *,
        ssid: str,
        bssid: str,
        wifi_channel: int,
        profile: str,
        beacon_interval_tu: int,
        amplitude: float,
        vendor_oui: bytes,
        vendor_type: int,
        vendor_magic: bytes,
        vendor_version: int,
        transmitter_id: int,
        experiment_id: int,
    ) -> None:
        self.ssid = ssid
        self.bssid = bssid
        self.wifi_channel = wifi_channel
        self.profile = profile
        self.beacon_interval_tu = beacon_interval_tu
        self.amplitude = amplitude
        self.vendor_oui = vendor_oui
        self.vendor_type = vendor_type
        self.vendor_magic = vendor_magic
        self.vendor_version = vendor_version
        self.transmitter_id = transmitter_id
        self.experiment_id = experiment_id

        if beacon_interval_tu <= 0:
            raise ValueError("Beacon interval must be positive.")
        if not 0 < amplitude <= 1.0:
            raise ValueError("Amplitude must be in (0, 1].")

        self._beacon_signature = inspect.signature(make_beacon_waveform)
        params = self._beacon_signature.parameters
        if "extra_ies" in params:
            self._vendor_argument_name = "extra_ies"
        elif "vendor_ie" in params:
            self._vendor_argument_name = "vendor_ie"
        else:
            raise RuntimeError(
                "make_beacon_waveform() does not yet support Vendor IE insertion.\n"
                "Extend it with either an `extra_ies` argument containing complete IE byte strings,\n"
                "or a `vendor_ie` argument containing one complete Vendor Specific IE.\n"
                "The IE must be inserted before the MPDU FCS is calculated."
            )

    @property
    def nominal_period_s(self) -> float:
        return self.beacon_interval_tu * TU_SECONDS

    def _scale_waveform(self, waveform: np.ndarray) -> np.ndarray:
        waveform = np.asarray(waveform, dtype=np.complex64)
        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        if peak <= 0.0:
            raise RuntimeError("Generated waveform is empty or has zero amplitude.")
        return (waveform * (self.amplitude / peak)).astype(np.complex64, copy=False)

    def build(self, packet_index: int) -> BuiltPacket:
        sequence_number = packet_index & 0xFFF
        timestamp_us = int(round(packet_index * self.nominal_period_s * 1e6))

        vendor_ie = build_vendor_specific_ie(
            oui=self.vendor_oui,
            vendor_type=self.vendor_type,
            magic=self.vendor_magic,
            version=self.vendor_version,
            transmitter_id=self.transmitter_id,
            experiment_id=self.experiment_id,
            packet_counter=packet_index & 0xFFFFFFFF,
        )

        kwargs: dict[str, Any] = {
            "ssid": self.ssid,
            "bssid": self.bssid,
            "channel": self.wifi_channel,
            "beacon_interval_tu": self.beacon_interval_tu,
            "sequence_number": sequence_number,
            "timestamp_us": timestamp_us,
            "profile": self.profile,
        }

        if self._vendor_argument_name == "extra_ies":
            kwargs["extra_ies"] = [vendor_ie]
        else:
            kwargs["vendor_ie"] = vendor_ie

        waveform, mpdu = make_beacon_waveform(**kwargs)
        waveform = self._scale_waveform(waveform)

        return BuiltPacket(
            waveform=waveform,
            mpdu=bytes(mpdu),
            metadata={
                "packet_type": "beacon",
                "sequence_number": sequence_number,
                "timestamp_us": timestamp_us,
                "vendor_packet_counter": packet_index & 0xFFFFFFFF,
                "vendor_ie_hex": vendor_ie.hex(),
            },
        )

    def describe(self) -> dict[str, Any]:
        return {
            "mode": self.mode_name,
            "phy": "802.11 legacy OFDM 20 MHz",
            "rate": "6 Mb/s BPSK 1/2",
            "ssid": self.ssid,
            "bssid": self.bssid,
            "wifi_channel": self.wifi_channel,
            "profile": self.profile,
            "beacon_interval_tu": self.beacon_interval_tu,
            "period_ms": self.nominal_period_s * 1e3,
            "vendor_oui": self.vendor_oui.hex(":"),
            "vendor_type": self.vendor_type,
            "vendor_magic": self.vendor_magic.decode("ascii", errors="replace"),
            "vendor_version": self.vendor_version,
            "transmitter_id": self.transmitter_id,
            "experiment_id": self.experiment_id,
        }


class BeamformingPacketBuilder(PacketBuilder):
    mode_name = "bf"

    def __init__(
        self,
        *,
        period_ms: float,
        amplitude: float,
        experiment_id: int,
        session_id: int,
        transmitter_id: int,
        receiver_group_id: int,
        burst_size: int,
        beam_id: int,
        codebook_id: int,
        antenna_mask: int,
        num_tx_antennas: int,
        num_rx_antennas_expected: int,
        num_spatial_streams: int,
        num_bf_ltf: int,
        profile_id: int,
        training_sequence_id: int,
        training_seed: int,
        center_frequency_hz: float,
        sample_rate_hz: float,
        bandwidth_hz: float,
        tx_gain_db: float,
        tx_channel: int,
        tx_antenna_id: int,
        guard_samples: int,
    ) -> None:
        if period_ms <= 0:
            raise ValueError("BF-like period must be positive")
        if not 0 < amplitude <= 1.0:
            raise ValueError("Amplitude must be in (0, 1]")
        if burst_size <= 0:
            raise ValueError("burst_size must be positive")
        if num_bf_ltf != NUM_BF_LTF:
            raise ValueError("ALB BF-like v1 requires exactly 8 BF-LTF")
        if profile_id not in (BF_PROFILE_ID, GOLAY52_PROFILE_ID):
            raise ValueError(f"Unsupported BF-like profile_id: {profile_id}")
        if (
            profile_id == GOLAY52_PROFILE_ID
            and training_sequence_id != GOLAY52_TRAINING_SEQUENCE_ID
        ):
            raise ValueError(
                "Golay52 profile requires --training-sequence-id 0x5201"
            )
        if num_tx_antennas != 1 or num_spatial_streams != 1:
            raise ValueError("ALB BF-like v1 is SISO: one TX antenna and one stream")
        if num_rx_antennas_expected != 1:
            raise ValueError("ALB BF-like v1 expects one RX antenna")
        self.period_ms = period_ms
        self.amplitude = amplitude
        self.experiment_id = experiment_id
        self.session_id = session_id
        self.transmitter_id = transmitter_id
        self.receiver_group_id = receiver_group_id
        self.burst_size = burst_size
        self.beam_id = beam_id
        self.codebook_id = codebook_id
        self.antenna_mask = antenna_mask
        self.num_tx_antennas = num_tx_antennas
        self.num_rx_antennas_expected = num_rx_antennas_expected
        self.num_spatial_streams = num_spatial_streams
        self.num_bf_ltf = num_bf_ltf
        self.profile_id = profile_id
        self.training_sequence_id = training_sequence_id
        self.training_seed = training_seed
        self.center_frequency_hz = int(round(center_frequency_hz))
        self.sample_rate_hz = int(round(sample_rate_hz))
        self.bandwidth_hz = int(round(bandwidth_hz))
        self.tx_gain_db_x100 = int(round(tx_gain_db * 100.0))
        self.tx_channel = tx_channel
        self.tx_antenna_id = tx_antenna_id
        self.guard_samples = guard_samples

    @property
    def nominal_period_s(self) -> float:
        return self.period_ms * 1e-3

    def build(self, packet_index: int) -> BuiltPacket:
        bf_data = BfData(
            experiment_id=self.experiment_id,
            session_id=self.session_id,
            transmitter_id=self.transmitter_id,
            receiver_group_id=self.receiver_group_id,
            packet_counter=packet_index,
            burst_id=packet_index // self.burst_size,
            sounding_index=packet_index % self.burst_size,
            beam_id=self.beam_id,
            codebook_id=self.codebook_id,
            antenna_mask=self.antenna_mask,
            num_tx_antennas=self.num_tx_antennas,
            num_spatial_streams=self.num_spatial_streams,
            num_bf_ltf=self.num_bf_ltf,
            training_sequence_id=self.training_sequence_id,
            training_seed=self.training_seed,
            center_frequency_hz=self.center_frequency_hz,
            sample_rate_hz=self.sample_rate_hz,
            bandwidth_hz=self.bandwidth_hz,
            tx_gain_db_x100=self.tx_gain_db_x100,
            tx_channel=self.tx_channel,
            tx_antenna_id=self.tx_antenna_id,
            frame_period_us=int(round(self.period_ms * 1000.0)),
            # v1 does not claim a valid TX timestamp until it is sourced from UHD.
            tx_timestamp_ns=0,
            scheduled_tx_time_ns=0,
            flags=0x02,
        )
        waveform, bf_sig, packed_data = build_bf_like_waveform(
            bf_data,
            num_bf_ltf=self.num_bf_ltf,
            training_sequence_id=self.training_sequence_id,
            profile_id=self.profile_id,
            guard_samples=self.guard_samples,
        )
        peak = float(np.max(np.abs(waveform))) if waveform.size else 0.0
        if peak <= 0.0:
            raise RuntimeError("Generated BF-like waveform has no energy")
        waveform = (waveform * (self.amplitude / peak)).astype(np.complex64)
        return BuiltPacket(
            waveform=waveform,
            mpdu=packed_data,
            metadata={
                "packet_type": "bf_like",
                "profile_id": self.profile_id,
                "packet_counter": packet_index,
                "burst_id": packet_index // self.burst_size,
                "sounding_index": packet_index % self.burst_size,
                "bf_sig_hex": bf_sig.hex(),
                "bf_data_header_crc32": int.from_bytes(packed_data[100:104], "little"),
                "bf_data_fcs32": int.from_bytes(packed_data[104:108], "little"),
            },
        )

    def describe(self) -> dict[str, Any]:
        return {
            "mode": self.mode_name,
            "profile": (
                GOLAY52_PROFILE_NAME
                if self.profile_id == GOLAY52_PROFILE_ID
                else BF_PROFILE_NAME
            ),
            "phy": "proprietary WiFi-like OFDM 20 MHz",
            "rate": "BF-SIG/BF-DATA BPSK 1/2",
            "period_ms": self.period_ms,
            "experiment_id": self.experiment_id,
            "session_id": self.session_id,
            "transmitter_id": self.transmitter_id,
            "receiver_group_id": self.receiver_group_id,
            "beam_id": self.beam_id,
            "codebook_id": self.codebook_id,
            "antenna_mask": self.antenna_mask,
            "training_sequence_id": self.training_sequence_id,
            "training_seed": self.training_seed,
            "guard_samples": self.guard_samples,
            **describe_bf_layout(self.profile_id),
        }


class HeNdpLikePacketBuilder(PacketBuilder):
    """Selectable 20/40 MHz HE-training packet with proprietary ALB identity."""

    mode_name = "he_ndp_like"

    def __init__(
        self,
        *,
        period_ms: float,
        amplitude: float,
        experiment_id: int,
        session_id: int,
        transmitter_id: int,
        receiver_group_id: int,
        bandwidth_mhz: int,
    ) -> None:
        if bandwidth_mhz not in (20, 40):
            raise ValueError("HE NDP-like bandwidth must be 20 or 40 MHz")
        if period_ms <= 0:
            raise ValueError("HE NDP-like period must be positive")
        if not 0 < amplitude <= 1.0:
            raise ValueError("Amplitude must be in (0, 1]")
        self.period_ms = period_ms
        self.amplitude = amplitude
        self.experiment_id = experiment_id
        self.session_id = session_id
        self.transmitter_id = transmitter_id
        self.receiver_group_id = receiver_group_id
        self.bandwidth_mhz = bandwidth_mhz

    @property
    def nominal_period_s(self) -> float:
        return self.period_ms * 1e-3

    def build(self, packet_index: int) -> BuiltPacket:
        phy = he_ndp_like_phy_20 if self.bandwidth_mhz == 20 else None
        builder = phy.build_he_ndp_like_waveform if phy is not None else build_he_ndp_like_waveform
        packet = builder(
            experiment_id=self.experiment_id,
            session_id=self.session_id,
            transmitter_id=self.transmitter_id,
            receiver_group_id=self.receiver_group_id,
            packet_counter=packet_index,
        )
        peak = float(np.max(np.abs(packet.waveform)))
        if peak <= 0:
            raise RuntimeError("Generated HE NDP-like waveform has no energy")
        waveform = (packet.waveform * (self.amplitude / peak)).astype(np.complex64)
        return BuiltPacket(
            waveform=waveform,
            mpdu=packet.mpdu,
            metadata={
                "packet_type": "he_ndp_like",
                "profile_id": (he_ndp_like_phy_20.PROFILE_ID if self.bandwidth_mhz == 20 else HE_NDP_LIKE_PROFILE_ID),
                "packet_counter": packet_index,
                "experiment_id": self.experiment_id,
                "session_id": self.session_id,
                "transmitter_id": self.transmitter_id,
                "receiver_group_id": self.receiver_group_id,
                "fcs32": int.from_bytes(packet.mpdu[-4:], "little"),
            },
        )

    def describe(self) -> dict[str, Any]:
        phy20 = self.bandwidth_mhz == 20
        profile_name = he_ndp_like_phy_20.PROFILE_NAME if phy20 else HE_NDP_LIKE_PROFILE_NAME
        layout = he_ndp_like_phy_20.describe_layout() if phy20 else describe_he_ndp_like_layout()
        return {
            "mode": self.mode_name,
            "profile": profile_name,
            "phy": f"HE-training NDP-like SISO {self.bandwidth_mhz} MHz with proprietary ALB-DATA",
            "period_ms": self.period_ms,
            "experiment_id": self.experiment_id,
            "session_id": self.session_id,
            "transmitter_id": self.transmitter_id,
            "receiver_group_id": self.receiver_group_id,
            "num_he_ltf": NUM_HE_LTF,
            **layout,
        }


def build_packet_builder(args: argparse.Namespace) -> PacketBuilder:
    if args.mode == "beacon":
        return BeaconPacketBuilder(
            ssid=args.ssid,
            bssid=args.bssid,
            wifi_channel=args.wifi_channel,
            profile=args.profile,
            beacon_interval_tu=args.beacon_interval_tu,
            amplitude=args.amplitude,
            vendor_oui=args.vendor_oui,
            vendor_type=args.vendor_type,
            vendor_magic=args.vendor_magic.encode("ascii"),
            vendor_version=args.vendor_version,
            transmitter_id=args.transmitter_id,
            experiment_id=args.experiment_id,
        )
    if args.mode == "bf":
        return BeamformingPacketBuilder(
            period_ms=args.period_ms,
            amplitude=args.amplitude,
            experiment_id=args.experiment_id,
            session_id=args.session_id,
            transmitter_id=args.transmitter_id,
            receiver_group_id=args.receiver_group_id,
            burst_size=args.burst_size,
            beam_id=args.beam_id,
            codebook_id=args.codebook_id,
            antenna_mask=args.antenna_mask,
            num_tx_antennas=args.num_tx_antennas,
            num_rx_antennas_expected=args.num_rx_antennas_expected,
            num_spatial_streams=args.num_spatial_streams,
            num_bf_ltf=args.num_bf_ltf,
            profile_id=args.bf_profile_id,
            training_sequence_id=args.training_sequence_id,
            training_seed=args.training_seed,
            center_frequency_hz=args.freq,
            sample_rate_hz=args.rate,
            bandwidth_hz=args.bandwidth,
            tx_gain_db=args.gain,
            tx_channel=args.channel,
            tx_antenna_id=args.tx_antenna_id,
            guard_samples=args.guard_samples,
        )
    if args.mode == "he_ndp_like":
        return HeNdpLikePacketBuilder(
            period_ms=args.period_ms,
            amplitude=args.amplitude,
            experiment_id=args.experiment_id,
            session_id=args.session_id,
            transmitter_id=args.transmitter_id,
            receiver_group_id=args.receiver_group_id,
            bandwidth_mhz=int(round(args.bandwidth / 1e6)),
        )
    raise ValueError(f"Unsupported mode: {args.mode}")


def wait_until_usrp_time(usrp: Any, target_time: float, lead_sec: float) -> float:
    while True:
        now = usrp.get_time_now().get_real_secs()
        remaining = target_time - lead_sec - now
        if remaining <= 0:
            return now
        time.sleep(min(remaining, 0.050))


def send_waveform_at(
    tx_streamer: Any,
    waveform: np.ndarray,
    tx_time: float,
    max_zero_sends: int = 50,
) -> tuple[int, int]:
    md = uhd.types.TXMetadata()
    md.has_time_spec = True
    md.time_spec = uhd.types.TimeSpec(float(tx_time))
    md.start_of_burst = True
    md.end_of_burst = False

    max_samps = tx_streamer.get_max_num_samps()
    offset = 0
    zero_send_count = 0
    consecutive_zero_sends = 0

    while offset < waveform.size:
        chunk = waveform[offset: offset + max_samps]
        is_last = offset + chunk.size >= waveform.size
        md.end_of_burst = is_last

        sent = tx_streamer.send(chunk, md)

        if sent == 0:
            zero_send_count += 1
            consecutive_zero_sends += 1
            if consecutive_zero_sends > max_zero_sends:
                raise RuntimeError(
                    f"UHD TX send returned 0 more than {max_zero_sends} consecutive times."
                )
            time.sleep(0.001)
            continue

        if sent < 0:
            raise RuntimeError(f"UHD TX send returned an invalid count: {sent}")

        offset += sent
        consecutive_zero_sends = 0
        md.has_time_spec = False
        md.start_of_burst = False

    return offset, zero_send_count


def send_untimed_samples(
    tx_streamer: Any,
    samples: np.ndarray,
    metadata: Any,
    max_zero_sends: int = 50,
) -> tuple[int, int]:
    """Send samples while preserving one already-open continuous UHD burst."""
    max_samps = tx_streamer.get_max_num_samps()
    offset = 0
    zero_send_count = 0
    consecutive_zero_sends = 0

    while offset < samples.size:
        chunk = samples[offset : offset + max_samps]
        sent = tx_streamer.send(chunk, metadata)
        if sent == 0:
            zero_send_count += 1
            consecutive_zero_sends += 1
            if consecutive_zero_sends > max_zero_sends:
                raise RuntimeError(
                    f"UHD TX send returned 0 more than {max_zero_sends} consecutive times."
                )
            time.sleep(0.001)
            continue
        if sent < 0:
            raise RuntimeError(f"UHD TX send returned an invalid count: {sent}")
        offset += sent
        consecutive_zero_sends = 0
        metadata.start_of_burst = False

    return offset, zero_send_count


def end_untimed_burst(tx_streamer: Any) -> None:
    """Close an already-open untimed UHD TX burst immediately."""
    metadata = uhd.types.TXMetadata()
    metadata.has_time_spec = False
    metadata.start_of_burst = False
    metadata.end_of_burst = True
    tx_streamer.send(
        np.zeros((1, 0), dtype=np.complex64),
        metadata,
    )


def resample_for_hardware(
    waveform: np.ndarray,
    waveform_rate_hz: float,
    hardware_rate_hz: float,
) -> np.ndarray:
    """Preserve waveform time scale when UHD cannot accept its native rate."""
    if math.isclose(
        waveform_rate_hz,
        hardware_rate_hz,
        rel_tol=0.0,
        abs_tol=1.0,
    ):
        return waveform
    ratio = Fraction(hardware_rate_hz / waveform_rate_hz).limit_denominator(
        4096
    )
    represented_rate = waveform_rate_hz * ratio.numerator / ratio.denominator
    if not math.isclose(
        represented_rate,
        hardware_rate_hz,
        rel_tol=0.0,
        abs_tol=1.0,
    ):
        raise RuntimeError(
            "Hardware-rate ratio cannot be represented accurately: "
            f"waveform={waveform_rate_hz}, hardware={hardware_rate_hz}"
        )
    try:
        from scipy.signal import resample_poly
    except ImportError as exc:
        raise RuntimeError(
            "scipy is required when --hardware-rate differs from --rate"
        ) from exc
    resampled = resample_poly(
        waveform,
        ratio.numerator,
        ratio.denominator,
    )
    target_samples = int(
        round(waveform.size * hardware_rate_hz / waveform_rate_hz)
    )
    return np.asarray(resampled[:target_samples], dtype=np.complex64)


def repeat_hardware_waveform(
    waveform: np.ndarray,
    repetitions: int,
    gap_samples: int,
) -> np.ndarray:
    """Repeat one logical packet on air while preserving its counter."""
    if repetitions == 1:
        return waveform
    gap = np.zeros(gap_samples, dtype=np.complex64)
    parts: list[np.ndarray] = []
    for repetition in range(repetitions):
        if repetition > 0 and gap_samples > 0:
            parts.append(gap)
        parts.append(waveform)
    return np.concatenate(parts).astype(np.complex64, copy=False)


def poll_async_tx_events(tx_streamer: Any, timeout_s: float = 0.0) -> list[str]:
    """
    Drain UHD asynchronous TX metadata when supported by the installed UHD binding.
    Typical events include burst ACK, underflow, time error and sequence error.
    """
    events: list[str] = []

    if uhd is None or not hasattr(tx_streamer, "recv_async_msg"):
        return events

    async_md = uhd.types.TXAsyncMetadata()

    while True:
        try:
            received = tx_streamer.recv_async_msg(async_md, timeout_s)
        except TypeError:
            # Some UHD Python versions accept only the metadata argument.
            received = tx_streamer.recv_async_msg(async_md)
        except Exception as exc:
            events.append(f"async_metadata_error:{exc!r}")
            break

        if not received:
            break

        event_code = getattr(async_md, "event_code", None)
        events.append(str(event_code))
        timeout_s = 0.0

    return events


def resolve_mode(args: argparse.Namespace) -> str:
    aliases = int(bool(args.beacon)) + int(bool(args.bf)) + int(bool(args.he_ndp_like))
    if aliases > 1:
        raise SystemExit("Use only one of --beacon or --bf.")

    if args.beacon:
        return "beacon"
    if args.bf:
        return "bf"
    if args.he_ndp_like:
        return "he_ndp_like"
    return args.mode


def make_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generic packet-mode WiFi transmitter for USRP."
    )

    p.add_argument("--mode", choices=["beacon", "bf", "he_ndp_like"], default="beacon")
    p.add_argument("--beacon", action="store_true", help="Alias for --mode beacon.")
    p.add_argument("--bf", action="store_true", help="Alias for --mode bf.")
    p.add_argument(
        "--he-ndp-like",
        action="store_true",
        help="Alias for --mode he_ndp_like (40 MHz).",
    )

    p.add_argument("--serial", default="")
    p.add_argument(
        "--device-args",
        default="",
        help=(
            "Raw UHD device arguments, for example addr=<n310-ip> "
            "for an N310. Mutually exclusive with --serial."
        ),
    )
    p.add_argument("--freq", type=float, default=2.412e9)
    p.add_argument("--rate", type=float, default=DEFAULT_SAMPLE_RATE)
    p.add_argument(
        "--hardware-rate",
        type=float,
        default=None,
        help=(
            "UHD TX rate when the radio cannot accept the waveform's native "
            "rate. Samples are rationally resampled before transmission."
        ),
    )
    p.add_argument("--gain", type=float, default=20.0)
    p.add_argument("--channel", type=int, default=0)
    p.add_argument("--antenna", default="TX/RX")
    p.add_argument("--bandwidth", type=float, default=20e6)
    p.add_argument(
        "--skip-bandwidth-setting",
        action="store_true",
        help=(
            "Do not reconfigure the radio's analog bandwidth. Useful on "
            "N310 when avoiding a redundant, slow RFIC recalibration."
        ),
    )

    p.add_argument("--ssid", default="SENSING_WIFI")
    p.add_argument("--bssid", type=validate_mac_address, default="02:11:22:33:44:55")
    p.add_argument("--wifi-channel", type=int, default=1)
    p.add_argument(
        "--profile",
        choices=["minimal", "router_like_wpa2"],
        default="router_like_wpa2",
    )
    p.add_argument(
        "--beacon-interval-tu",
        type=int,
        default=DEFAULT_BEACON_INTERVAL_TU,
        help="100 TU corresponds to 102.4 ms.",
    )

    p.add_argument("--vendor-oui", type=lambda x: parse_hex_bytes(x, 3), default=b"\x02\x11\x22")
    p.add_argument("--vendor-type", type=int, default=1)
    p.add_argument("--vendor-magic", default="ALBSENS")
    p.add_argument("--vendor-version", type=int, default=1)
    p.add_argument("--transmitter-id", type=int, default=1)
    p.add_argument("--experiment-id", type=int, default=1)

    p.add_argument("--period-ms", type=float, default=100.0)
    p.add_argument("--session-id", type=int, default=1)
    p.add_argument("--receiver-group-id", type=int, default=0)
    p.add_argument("--burst-size", type=int, default=1)
    p.add_argument("--beam-id", type=int, default=0)
    p.add_argument("--codebook-id", type=int, default=0)
    p.add_argument("--antenna-mask", type=lambda value: int(value, 0), default=1)
    p.add_argument("--num-tx-antennas", type=int, default=1)
    p.add_argument("--num-rx-antennas-expected", type=int, default=1)
    p.add_argument("--num-spatial-streams", type=int, default=1)
    p.add_argument("--num-bf-ltf", type=int, default=8)
    p.add_argument(
        "--bf-profile-id",
        type=int,
        choices=[BF_PROFILE_ID, GOLAY52_PROFILE_ID],
        default=BF_PROFILE_ID,
        help="1=LFSR legacy profile; 2=Golay-52 mapped over active subcarriers.",
    )
    p.add_argument(
        "--training-sequence-id",
        type=lambda value: int(value, 0),
        default=1,
    )
    p.add_argument("--training-seed", type=int, default=1)
    p.add_argument("--tx-antenna-id", type=int, default=0)
    p.add_argument("--guard-samples", type=int, default=160)

    p.add_argument("--num-packets", "--num-beacons", dest="num_packets", type=int, default=5000)
    p.add_argument("--packet-repetitions", type=int, default=1)
    p.add_argument("--packet-repeat-gap-ms", type=float, default=0.5)
    p.add_argument("--start-delay-sec", type=float, default=2.0)
    p.add_argument("--tx-lead-sec", type=float, default=0.020)
    p.add_argument(
        "--tx-strategy",
        choices=["auto", "continuous", "streamed", "timed"],
        default="auto",
        help=(
            "auto uses one continuous zero-padded burst for BF-like and "
            "per-packet timed bursts for beacons; streamed keeps one UHD "
            "burst open and sends one zero-padded period at a time"
        ),
    )
    p.add_argument(
        "--stream-batch-packets",
        type=int,
        default=20,
        help="Periods grouped into each host buffer for --tx-strategy streamed.",
    )
    p.add_argument(
        "--stream-prefetch-batches",
        type=int,
        default=3,
        help=(
            "Number of streamed buffers prepared ahead of the UHD sender. "
            "Prefetching prevents gaps while the next packet batch is built."
        ),
    )
    p.add_argument(
        "--stream-leading-guard-ms",
        type=float,
        default=1.0,
        help="Zero guard before every packet in streamed mode.",
    )
    p.add_argument(
        "--amplitude",
        type=float,
        default=None,
        help="Digital peak target (default: 0.68 for BF-like, 0.55 for beacon).",
    )

    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--save-first-npz",
        default="results/wifi_debug/first_tx_packet.npz",
    )
    p.add_argument(
        "--local-json",
        default="results/wifi_online/live_wifi_tx_state.json",
    )
    p.add_argument("--progress-every", type=int, default=10)

    return p


def main() -> None:
    parser = make_parser()
    args = parser.parse_args()
    if args.serial and args.device_args:
        parser.error("Use either --serial or --device-args, not both.")
    args.mode = resolve_mode(args)
    if args.amplitude is None:
        args.amplitude = 0.68 if args.mode in ("bf", "he_ndp_like") else 0.55
    tx_strategy = args.tx_strategy
    if tx_strategy == "auto":
        tx_strategy = "streamed" if args.mode == "he_ndp_like" else (
            "continuous" if args.mode == "bf" else "timed"
        )

    if args.mode == "he_ndp_like":
        bandwidth_mhz = int(round(args.bandwidth / 1e6))
        if bandwidth_mhz not in (20, 40):
            raise SystemExit("HE NDP-like requires --bandwidth 20e6 or 40e6.")
        required_rate = float(bandwidth_mhz * 1_000_000)
    else:
        required_rate = SAMPLE_RATE

    if abs(args.rate - required_rate) > 1.0:
        raise SystemExit(
            f"Mode {args.mode} with {args.bandwidth/1e6:.0f} MHz bandwidth "
            f"requires {required_rate:.0f} samples/s."
        )
    if args.hardware_rate is not None and args.hardware_rate <= 0:
        raise SystemExit("--hardware-rate must be > 0.")
    hardware_rate = args.hardware_rate or args.rate
    if args.tx_lead_sec <= 0:
        raise SystemExit("--tx-lead-sec must be > 0.")
    if args.start_delay_sec <= args.tx_lead_sec:
        raise SystemExit("--start-delay-sec should exceed --tx-lead-sec.")
    if args.num_packets <= 0:
        raise SystemExit("--num-packets must be > 0.")
    if args.packet_repetitions <= 0:
        raise SystemExit("--packet-repetitions must be > 0.")
    if args.packet_repeat_gap_ms < 0:
        raise SystemExit("--packet-repeat-gap-ms cannot be negative.")
    if args.stream_batch_packets <= 0:
        raise SystemExit("--stream-batch-packets must be > 0.")
    if args.stream_prefetch_batches <= 0:
        raise SystemExit("--stream-prefetch-batches must be > 0.")
    if args.stream_leading_guard_ms < 0:
        raise SystemExit("--stream-leading-guard-ms cannot be negative.")
    if args.mode == "beacon" and len(args.vendor_magic.encode("ascii")) > 8:
        raise SystemExit("--vendor-magic must contain at most 8 ASCII bytes.")

    if args.mode == "beacon":
        validate_rf_channel_consistency(args.freq, args.wifi_channel)

    builder = build_packet_builder(args)
    first = builder.build(0)

    repeat_gap_samples = int(
        round(args.packet_repeat_gap_ms * 1e-3 * hardware_rate)
    )

    def hardware_waveform_for(built: Any) -> np.ndarray:
        return repeat_hardware_waveform(
            resample_for_hardware(
                built.waveform,
                args.rate,
                hardware_rate,
            ),
            args.packet_repetitions,
            repeat_gap_samples,
        )

    period_s = builder.nominal_period_s
    configured_period_s = (
        args.beacon_interval_tu * TU_SECONDS
        if args.mode == "beacon"
        else args.period_ms * 1e-3
    )
    if not math.isclose(period_s, configured_period_s, rel_tol=0.0, abs_tol=1e-15):
        raise RuntimeError("Internal packet period inconsistency.")

    save_path = Path(args.save_first_npz)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        save_path,
        waveform=first.waveform,
        mpdu=np.frombuffer(first.mpdu, dtype=np.uint8),
        sample_rate_hz=np.array([args.rate], dtype=np.float64),
        metadata_json=np.array([json.dumps(first.metadata)]),
    )

    description = builder.describe()

    print(f"{args.mode.upper()} USRP TX configuration")
    for key, value in description.items():
        print(f"  {key}: {value}")
    print(f"  RF frequency: {args.freq / 1e6:.3f} MHz")
    print(f"  sample rate: {args.rate / 1e6:.3f} Msps")
    print(f"  UHD hardware rate: {hardware_rate / 1e6:.3f} Msps")
    print(f"  TX gain: {args.gain:.1f} dB")
    print(f"  TX strategy: {tx_strategy}")
    print(f"  amplitude peak target: {args.amplitude:.3f}")
    print(f"  first waveform samples: {first.waveform.size}")
    print(f"  first waveform duration: {first.waveform.size / args.rate * 1e6:.3f} us")
    print(f"  first control payload bytes: {len(first.mpdu)}")
    print(f"  first packet NPZ: {save_path}")

    base_state: dict[str, Any] = {
        "schema_version": "wifi_tx_v2",
        "role": "tx",
        "mode": args.mode,
        "valid": True,
        "error": None,
        "freq_hz": args.freq,
        "sample_rate_hz": args.rate,
        "hardware_rate_hz": hardware_rate,
        "gain_db": args.gain,
        "device_args": (
            args.device_args
            if args.device_args
            else f"serial={args.serial}"
            if args.serial
            else ""
        ),
        "radio_channel": args.channel,
        "antenna": args.antenna,
        "bandwidth_hz": args.bandwidth,
        "bandwidth_setting_skipped": args.skip_bandwidth_setting,
        "period_s": period_s,
        "period_ms": period_s * 1e3,
        "tx_strategy": tx_strategy,
        "stream_batch_packets": args.stream_batch_packets,
        "stream_prefetch_batches": args.stream_prefetch_batches,
        "stream_leading_guard_ms": args.stream_leading_guard_ms,
        "num_packets_requested": args.num_packets,
        "packet_builder": description,
        "ppdu_samples": int(first.waveform.size),
        "ppdu_duration_us": float(first.waveform.size / args.rate * 1e6),
        "mpdu_bytes": len(first.mpdu),
    }

    if args.dry_run:
        state = dict(base_state)
        state.update(
            timestamp_utc=utc_now_iso(),
            status="dry_run",
            first_packet_metadata=first.metadata,
        )
        atomic_write_json(args.local_json, state)
        print("Dry run completed; no RF transmitted.")
        return

    if uhd is None:
        raise SystemExit(
            "Python package 'uhd' is unavailable. Activate the UHD virtual environment."
        )

    device_args = (
        args.device_args
        if args.device_args
        else f"serial={args.serial}"
        if args.serial
        else ""
    )
    usrp = uhd.usrp.MultiUSRP(device_args)

    usrp.set_tx_rate(hardware_rate, args.channel)
    usrp.set_tx_freq(uhd.types.TuneRequest(args.freq), args.channel)
    usrp.set_tx_gain(args.gain, args.channel)

    if hasattr(usrp, "set_tx_bandwidth") and not args.skip_bandwidth_setting:
        usrp.set_tx_bandwidth(args.bandwidth, args.channel)

    if args.antenna:
        usrp.set_tx_antenna(args.antenna, args.channel)

    actual_rate = float(usrp.get_tx_rate(args.channel))
    actual_freq = float(usrp.get_tx_freq(args.channel))
    actual_gain = float(usrp.get_tx_gain(args.channel))
    actual_antenna = str(usrp.get_tx_antenna(args.channel))

    if abs(actual_rate - hardware_rate) > 1.0:
        raise RuntimeError(
            "Actual TX rate differs: "
            f"requested={hardware_rate}, actual={actual_rate}."
        )
    if abs(actual_freq - args.freq) > 1e3:
        raise RuntimeError(f"Actual TX frequency differs: requested={args.freq}, actual={actual_freq}.")

    print("USRP applied settings")
    print(f"  actual TX rate: {actual_rate / 1e6:.6f} Msps")
    print(f"  actual TX frequency: {actual_freq / 1e6:.6f} MHz")
    print(f"  actual TX gain: {actual_gain:.2f} dB")
    print(f"  actual TX antenna: {actual_antenna}")

    usrp.set_time_now(uhd.types.TimeSpec(0.0))
    time.sleep(0.1)

    stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
    stream_args.channels = [args.channel]
    tx_streamer = usrp.get_tx_stream(stream_args)

    start_time = usrp.get_time_now().get_real_secs() + args.start_delay_sec

    print(f"USRP time now: {usrp.get_time_now().get_real_secs():.6f} s")
    if tx_strategy == "timed":
        print(f"First packet scheduled at: {start_time:.6f} s")
    else:
        print(f"Continuous burst starts after: {args.start_delay_sec:.3f} s")
    print("Transmitting; press Ctrl+C to stop.")

    sent_packets = 0
    total_sent_samples = 0
    total_zero_sends = 0
    async_event_counts: dict[str, int] = {}
    last_error: str | None = None
    continuous_metadata: Any | None = None
    continuous_burst_closed = False

    try:
        if tx_strategy == "continuous":
            period_samples = int(round(period_s * hardware_rate))
            first_hardware_waveform = hardware_waveform_for(first)
            if first_hardware_waveform.size > period_samples:
                raise RuntimeError(
                    f"Packet has {first_hardware_waveform.size} samples but the period "
                    f"contains only {period_samples}."
                )
            total_period_samples = period_samples * args.num_packets
            print(
                f"Building continuous buffer: {total_period_samples} samples "
                f"({total_period_samples * np.dtype(np.complex64).itemsize / 1e9:.3f} GB)"
            )
            tx_buffer = np.zeros(total_period_samples, dtype=np.complex64)
            last_built = first
            for packet_index in range(args.num_packets):
                built = first if packet_index == 0 else builder.build(packet_index)
                hardware_waveform = (
                    first_hardware_waveform
                    if packet_index == 0
                    else hardware_waveform_for(built)
                )
                start = packet_index * period_samples
                tx_buffer[start : start + hardware_waveform.size] = (
                    hardware_waveform
                )
                last_built = built
                if args.progress_every > 0 and packet_index % args.progress_every == 0:
                    print(f"prepared packet={packet_index}/{args.num_packets}")

            continuous_metadata = uhd.types.TXMetadata()
            continuous_metadata.has_time_spec = False
            continuous_metadata.start_of_burst = True
            continuous_metadata.end_of_burst = False
            time.sleep(args.start_delay_sec)
            state = dict(base_state)
            state.update(
                timestamp_utc=utc_now_iso(),
                status="transmitting",
                last_packet_index=None,
                last_packet_metadata=first.metadata,
                last_scheduled_usrp_time=None,
                usrp_time_now=usrp.get_time_now().get_real_secs(),
                last_sent_samples=0,
                total_sent_samples=0,
                total_zero_sends=0,
                sent_packets=0,
                async_event_counts=async_event_counts,
                last_error=None,
            )
            atomic_write_json(args.local_json, state)

            sent, zero_sends = send_untimed_samples(
                tx_streamer,
                tx_buffer,
                continuous_metadata,
            )
            sent_packets = args.num_packets
            total_sent_samples = sent
            total_zero_sends = zero_sends
            now = usrp.get_time_now().get_real_secs()
            state = dict(base_state)
            state.update(
                timestamp_utc=utc_now_iso(),
                status="transmitting",
                last_packet_index=args.num_packets - 1,
                last_packet_metadata=last_built.metadata,
                last_scheduled_usrp_time=None,
                usrp_time_now=now,
                last_sent_samples=sent,
                total_sent_samples=total_sent_samples,
                total_zero_sends=total_zero_sends,
                sent_packets=sent_packets,
                async_event_counts=async_event_counts,
                last_error=None,
            )
            atomic_write_json(args.local_json, state)
        elif tx_strategy == "streamed":
            period_samples = int(round(period_s * hardware_rate))
            leading_guard_samples = int(
                round(args.stream_leading_guard_ms * 1e-3 * hardware_rate)
            )
            if leading_guard_samples >= period_samples:
                raise RuntimeError(
                    "Stream leading guard must be shorter than one period."
                )
            continuous_metadata = uhd.types.TXMetadata()
            continuous_metadata.has_time_spec = False
            continuous_metadata.start_of_burst = True
            continuous_metadata.end_of_burst = False
            batch_queue: queue.Queue[Any] = queue.Queue(
                maxsize=args.stream_prefetch_batches
            )

            def produce_stream_batches() -> None:
                try:
                    for batch_start in range(
                        0,
                        args.num_packets,
                        args.stream_batch_packets,
                    ):
                        batch_count = min(
                            args.stream_batch_packets,
                            args.num_packets - batch_start,
                        )
                        batch_buffer = np.zeros(
                            batch_count * period_samples,
                            dtype=np.complex64,
                        )
                        batch_last = first
                        for batch_offset in range(batch_count):
                            packet_index = batch_start + batch_offset
                            built = (
                                first
                                if packet_index == 0
                                else builder.build(packet_index)
                            )
                            hardware_waveform = hardware_waveform_for(built)
                            if (
                                leading_guard_samples + hardware_waveform.size
                                > period_samples
                            ):
                                raise RuntimeError(
                                    "Packet plus stream leading guard exceeds "
                                    "one period."
                                )
                            start = (
                                batch_offset * period_samples
                                + leading_guard_samples
                            )
                            batch_buffer[
                                start : start + hardware_waveform.size
                            ] = hardware_waveform
                            batch_last = built
                        batch_queue.put(
                            (
                                batch_start,
                                batch_count,
                                batch_buffer,
                                batch_last,
                            )
                        )
                except BaseException as error:
                    batch_queue.put(error)
                finally:
                    batch_queue.put(None)

            producer_thread = threading.Thread(
                target=produce_stream_batches,
                name="wifi-stream-prefetch",
                daemon=True,
            )
            producer_thread.start()

            # Allow the producer to fill its bounded queue before RF starts.
            first_item = batch_queue.get()
            if isinstance(first_item, BaseException):
                raise first_item
            if first_item is None:
                raise RuntimeError("Stream producer returned no batches.")
            time.sleep(args.start_delay_sec)
            last_built = first
            item: Any = first_item
            batch_reports: list[tuple[int, int, int, int]] = []
            while item is not None:
                if isinstance(item, BaseException):
                    raise item
                batch_start, batch_count, batch_buffer, batch_last = item
                sent, zero_sends = send_untimed_samples(
                    tx_streamer,
                    batch_buffer,
                    continuous_metadata,
                )
                sent_packets += batch_count
                total_sent_samples += sent
                total_zero_sends += zero_sends
                last_built = batch_last
                batch_reports.append(
                    (batch_start, batch_count, sent, zero_sends)
                )

                # Do no logging, JSON writes or waveform construction here:
                # the next UHD send must begin immediately to keep RF
                # continuous. The producer has already prepared this item.
                item = batch_queue.get()

            producer_thread.join(timeout=5.0)
            if producer_thread.is_alive():
                raise RuntimeError("Stream producer did not terminate.")

            # Close the continuous UHD burst immediately after the final
            # streamed batch. Waiting for async metadata while the burst
            # remains open can make the N310 report a terminal underflow.
            end_untimed_burst(tx_streamer)
            continuous_burst_closed = True

            async_events = poll_async_tx_events(
                tx_streamer,
                timeout_s=0.1,
            )
            async_events.extend(
                poll_async_tx_events(
                    tx_streamer,
                    timeout_s=0.0,
                )
            )
            for event in async_events:
                async_event_counts[event] = (
                    async_event_counts.get(event, 0) + 1
                )
            now = usrp.get_time_now().get_real_secs()
            if args.progress_every > 0:
                print(
                    f"streamed batches={len(batch_reports)} "
                    f"packets={sent_packets}/{args.num_packets} "
                    f"usrp_now={now:.6f} "
                    f"zero_sends={total_zero_sends} "
                    f"async={async_events or 'none'}"
                )
            state = dict(base_state)
            state.update(
                timestamp_utc=utc_now_iso(),
                status="transmitting",
                last_packet_index=sent_packets - 1,
                last_packet_metadata=last_built.metadata,
                last_scheduled_usrp_time=None,
                usrp_time_now=now,
                last_sent_samples=(
                    batch_reports[-1][2] if batch_reports else 0
                ),
                total_sent_samples=total_sent_samples,
                total_zero_sends=total_zero_sends,
                sent_packets=sent_packets,
                async_event_counts=async_event_counts,
                last_error=None,
            )
            atomic_write_json(args.local_json, state)
        else:
            for packet_index in range(args.num_packets):
                tx_time = start_time + packet_index * period_s
                built = builder.build(packet_index)
                hardware_waveform = hardware_waveform_for(built)

                if hardware_waveform.size > round(period_s * hardware_rate):
                    raise RuntimeError(
                        "Repeated packet waveform exceeds one period."
                    )

                before_send = wait_until_usrp_time(usrp, tx_time, args.tx_lead_sec)
                late_by_s = before_send - tx_time
                if late_by_s > 0:
                    print(
                        f"WARNING packet={packet_index} late by {late_by_s * 1e3:.3f} ms",
                        file=sys.stderr,
                    )

                sent, zero_sends = send_waveform_at(
                    tx_streamer=tx_streamer,
                    waveform=hardware_waveform,
                    tx_time=tx_time,
                )

                sent_packets += 1
                total_sent_samples += sent
                total_zero_sends += zero_sends

                async_events = poll_async_tx_events(tx_streamer, timeout_s=0.0)
                for event in async_events:
                    async_event_counts[event] = async_event_counts.get(event, 0) + 1

                now = usrp.get_time_now().get_real_secs()

                if args.progress_every > 0 and packet_index % args.progress_every == 0:
                    print(
                        f"packet={packet_index} "
                        f"scheduled={tx_time:.6f} "
                        f"usrp_now={now:.6f} "
                        f"sent={sent} "
                        f"zero_sends={zero_sends} "
                        f"async={async_events or 'none'}"
                    )

                state = dict(base_state)
                state.update(
                    timestamp_utc=utc_now_iso(),
                    status="transmitting",
                    last_packet_index=packet_index,
                    last_packet_metadata=built.metadata,
                    last_scheduled_usrp_time=tx_time,
                    usrp_time_now=now,
                    last_sent_samples=sent,
                    total_sent_samples=total_sent_samples,
                    total_zero_sends=total_zero_sends,
                    sent_packets=sent_packets,
                    async_event_counts=async_event_counts,
                    last_error=None,
                )
                atomic_write_json(args.local_json, state)

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        last_error = "KeyboardInterrupt"

    except Exception as exc:
        last_error = repr(exc)
        state = dict(base_state)
        state.update(
            timestamp_utc=utc_now_iso(),
            status="error",
            valid=False,
            error=last_error,
            sent_packets=sent_packets,
            total_sent_samples=total_sent_samples,
            total_zero_sends=total_zero_sends,
            async_event_counts=async_event_counts,
        )
        atomic_write_json(args.local_json, state)
        raise

    finally:
        if continuous_metadata is not None and not continuous_burst_closed:
            end_untimed_burst(tx_streamer)
            continuous_burst_closed = True
            for event in poll_async_tx_events(tx_streamer, timeout_s=0.1):
                async_event_counts[event] = async_event_counts.get(event, 0) + 1
        state = dict(base_state)
        state.update(
            timestamp_utc=utc_now_iso(),
            status="stopped",
            valid=last_error is None or last_error == "KeyboardInterrupt",
            error=last_error,
            sent_packets=sent_packets,
            total_sent_samples=total_sent_samples,
            total_zero_sends=total_zero_sends,
            async_event_counts=async_event_counts,
            usrp_time_now=usrp.get_time_now().get_real_secs(),
        )
        atomic_write_json(args.local_json, state)

    print("TX stopped.")
    print(f"Sent packets: {sent_packets}")
    print(f"Total sent samples: {total_sent_samples}")
    print(f"Total zero sends: {total_zero_sends}")
    print(f"Async TX events: {async_event_counts or 'none'}")
    print(f"Online JSON: {args.local_json}")


if __name__ == "__main__":
    main()
