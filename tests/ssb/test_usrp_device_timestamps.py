from __future__ import annotations

import argparse
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "python"
    / "ssb_python"
    / "profile_online_datassb_pipeline.py"
)


def load_pipeline(monkeypatch):
    class FakeErrorCode:
        none = "none"

    class FakeMetadata:
        def __init__(self):
            self.error_code = FakeErrorCode.none
            self.has_time_spec = False
            self.time_spec = None

        def strerror(self):
            return "fake error"

    class FakeStreamMode:
        num_done = "num_done"

    class FakeStreamCommand:
        def __init__(self, mode):
            self.mode = mode
            self.num_samps = 0
            self.stream_now = False

    class FakeTimeSpec:
        def __init__(self, seconds):
            self.seconds = seconds

        def get_real_secs(self):
            return self.seconds

    uhd = types.ModuleType("uhd")
    uhd.types = types.SimpleNamespace(
        RXMetadata=FakeMetadata,
        RXMetadataErrorCode=FakeErrorCode,
        StreamMode=FakeStreamMode,
        StreamCMD=FakeStreamCommand,
        TimeSpec=FakeTimeSpec,
        TuneRequest=lambda frequency: frequency,
    )
    uhd.usrp = types.SimpleNamespace(MultiUSRP=None)
    monkeypatch.setitem(sys.modules, "uhd", uhd)

    extraction = types.ModuleType("extract_datassb_offline")
    extraction.detect_best_pss_timing = lambda **_kwargs: None
    extraction.ofdm_demodulate_centered = lambda **_kwargs: None
    monkeypatch.setitem(sys.modules, "extract_datassb_offline", extraction)

    module_name = "profile_online_datassb_pipeline_timestamp_test"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def test_multichunk_capture_keeps_first_sample_time(monkeypatch) -> None:
    pipeline = load_pipeline(monkeypatch)

    class Streamer:
        def __init__(self):
            self.calls = 0

        def issue_stream_cmd(self, _command):
            pass

        def recv(self, output, metadata, _timeout):
            self.calls += 1
            metadata.has_time_spec = True
            metadata.time_spec = pipeline.uhd.types.TimeSpec(
                1.25 if self.calls == 1 else 99.0
            )
            count = min(4, output.size)
            output[:count] = self.calls
            return count

    captured = pipeline.capture_one_block_with_metadata(
        Streamer(),
        total_samples=6,
        max_samps=4,
        sample_rate_hz=8.0,
    )

    assert captured.block_start_device_ticks == 10
    assert captured.tick_rate_hz == 8
    np.testing.assert_array_equal(
        captured.waveform,
        np.asarray([1, 1, 1, 1, 2, 2], dtype=np.complex64),
    )


def test_capture_rejects_first_chunk_without_time_spec(monkeypatch) -> None:
    pipeline = load_pipeline(monkeypatch)

    class Streamer:
        def issue_stream_cmd(self, _command):
            pass

        def recv(self, output, metadata, _timeout):
            metadata.has_time_spec = False
            output[0] = 1
            return 1

    try:
        pipeline.capture_one_block_with_metadata(
            Streamer(),
            total_samples=1,
            max_samps=1,
            sample_rate_hz=15.36e6,
        )
    except RuntimeError as error:
        assert "missing time_spec" in str(error)
    else:
        raise AssertionError("missing UHD timestamp was accepted")


def test_configure_usrp_resets_only_its_local_epoch(monkeypatch) -> None:
    pipeline = load_pipeline(monkeypatch)

    class FakeUsrp:
        def __init__(self, device_args):
            self.device_args = device_args
            self.time_spec = None

        def set_rx_rate(self, *_args):
            pass

        def set_rx_freq(self, *_args):
            pass

        def set_rx_gain(self, *_args):
            pass

        def set_time_now(self, time_spec):
            self.time_spec = time_spec

        def get_mboard_name(self):
            return "fake"

        def get_rx_num_channels(self):
            return 1

        def get_rx_rate(self, _channel):
            return 15.36e6

        def get_rx_freq(self, _channel):
            return 3.5e9

        def get_rx_gain(self, _channel):
            return 60.0

    created = []

    def make_usrp(device_args):
        usrp = FakeUsrp(device_args)
        created.append(usrp)
        return usrp

    pipeline.uhd.usrp.MultiUSRP = make_usrp
    monkeypatch.setattr(pipeline.time, "sleep", lambda _seconds: None)
    args = argparse.Namespace(
        serial="fake",
        device_args="num_recv_frames=256",
        channel=0,
        rate=15.36e6,
        freq=3.5e9,
        gain=60.0,
        antenna="",
        settle_sec=0.0,
    )

    pipeline.configure_usrp(args)

    assert created[0].device_args == "serial=fake,num_recv_frames=256"
    assert created[0].time_spec.get_real_secs() == 0.0
