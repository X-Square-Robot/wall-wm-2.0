"""Tests for X2RobotFrameDecoder -- backend selection and interface."""

import logging
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from x2robot_dataset_v2.readers.frame_decoder import X2RobotFrameDecoder


class TestDecoderInit:
    def test_valid_backends(self) -> None:
        for backend in X2RobotFrameDecoder.BACKENDS:
            # Should not raise -- just checks initialization logic
            decoder = X2RobotFrameDecoder(backend=backend)
            assert decoder.backend == backend

    def test_invalid_backend(self) -> None:
        with pytest.raises(ValueError, match="Unknown backend"):
            X2RobotFrameDecoder(backend="invalid_backend")

    def test_default_backend(self) -> None:
        decoder = X2RobotFrameDecoder()
        assert decoder.backend == "av"

    def test_device_stored(self) -> None:
        decoder = X2RobotFrameDecoder(backend="torchcodec", device="cuda:0")
        assert decoder.device == "cuda:0"


class TestDecoderEmptyInput:
    def test_empty_frame_indices(self) -> None:
        decoder = X2RobotFrameDecoder(backend="torchcodec")
        result = decoder.decode_frames("/nonexistent.mp4", [])
        assert result == []


class TestDecoderDiagnostics:
    def test_slow_decode_warns_with_path(self, monkeypatch, caplog) -> None:
        monkeypatch.setenv("X2ROBOT_SLOW_VIDEO_DECODE_WARN_S", "1.0")
        decoder = X2RobotFrameDecoder(backend="torchcodec")
        monkeypatch.setattr(
            decoder,
            "_decode_torchcodec",
            lambda video_path, frame_indices: ["frame"] * len(frame_indices),
        )
        times = iter([10.0, 12.5])
        monkeypatch.setattr(
            "x2robot_dataset_v2.readers.frame_decoder.time.perf_counter",
            lambda: next(times),
        )

        caplog.set_level(
            logging.WARNING,
            logger="x2robot_dataset_v2.readers.frame_decoder",
        )

        result = decoder.decode_frames("/tmp/example.mp4", [10, 40])

        assert result == ["frame", "frame"]
        assert "Slow video random-access decode" in caplog.text
        assert "/tmp/example.mp4" in caplog.text
        assert "frame_span=30" in caplog.text


def _install_fake_av(monkeypatch, frame_numbers):
    class _FakeFrame:
        def __init__(self, idx: int) -> None:
            self.pts = idx
            self._arr = np.full((1, 1, 3), idx % 255, dtype=np.uint8)

        def reformat(self, *, format: str, threads: int | None = None):
            assert format == "rgb24" and threads in (None, 1)
            self._format = format
            return self

        def to_ndarray(self, format=None):
            assert format == "rgb24" or getattr(self, "_format", None) == "rgb24"
            return self._arr

    class _FakeContainer:
        def __init__(self) -> None:
            self.seek_calls = []
            self.closed = False
            self._seek_pos = 0
            self.streams = SimpleNamespace(
                video=[
                    SimpleNamespace(
                        time_base=1,
                        average_rate=1,
                        guessed_rate=None,
                        codec_context=SimpleNamespace(thread_type=None),
                    )
                ]
            )

        def seek(self, pts, stream=None, backward=True):
            assert backward is True
            self.seek_calls.append(pts)
            self._seek_pos = pts

        def decode(self, video=0):
            assert video == 0
            for idx in frame_numbers:
                if idx >= self._seek_pos:
                    yield _FakeFrame(idx)

        def close(self):
            self.closed = True

    containers = []

    def _open(path):
        container = _FakeContainer()
        containers.append(container)
        return container

    monkeypatch.setitem(sys.modules, "av", SimpleNamespace(open=_open))
    return containers


class TestDecoderAVSequentialWindow:
    def test_single_frame_uses_per_frame_seek(self, monkeypatch) -> None:
        containers = _install_fake_av(monkeypatch, range(0, 100))
        decoder = X2RobotFrameDecoder(backend="av")

        frames = decoder._decode_av("/tmp/a.mp4", [10])

        assert [int(frame[0, 0, 0]) for frame in frames] == [10]
        assert containers[0].seek_calls == [10]
        assert containers[0].closed is True
        assert decoder._last_decode_profile["mode"] == "per_frame_seek"
        assert decoder._last_decode_profile["seek_count"] == 1

    def test_small_span_multi_frame_uses_one_sequential_seek(
        self, monkeypatch
    ) -> None:
        containers = _install_fake_av(monkeypatch, range(0, 100))
        decoder = X2RobotFrameDecoder(backend="av")

        frames = decoder._decode_av("/tmp/a.mp4", [10, 26, 42, 58, 74])

        assert [int(frame[0, 0, 0]) for frame in frames] == [10, 26, 42, 58, 74]
        assert containers[0].seek_calls == [10]
        assert decoder._last_decode_profile["mode"] == "sequential_window"
        assert decoder._last_decode_profile["seek_count"] == 1
        assert decoder._last_decode_profile["frame_span"] == 64

    def test_duplicate_indices_are_restored_in_original_order(self, monkeypatch) -> None:
        containers = _install_fake_av(monkeypatch, range(0, 32))
        decoder = X2RobotFrameDecoder(backend="av")

        frames = decoder._decode_av("/tmp/a.mp4", [0, 0, 16])

        assert [int(frame[0, 0, 0]) for frame in frames] == [0, 0, 16]
        assert containers[0].seek_calls == [0]
        assert decoder._last_decode_profile["mode"] == "sequential_window"
        assert decoder._last_decode_profile["unique_requested_frames"] == 2

    def test_zero_span_threshold_disables_sequential_decode(self, monkeypatch) -> None:
        monkeypatch.setenv("X2ROBOT_AV_SEQUENTIAL_SPAN_MAX", "0")
        containers = _install_fake_av(monkeypatch, range(0, 32))
        decoder = X2RobotFrameDecoder(backend="av")

        frames = decoder._decode_av("/tmp/a.mp4", [10, 12])

        assert [int(frame[0, 0, 0]) for frame in frames] == [10, 12]
        assert containers[0].seek_calls == [10, 12]
        assert decoder._last_decode_profile["mode"] == "per_frame_seek"
        assert decoder._last_decode_profile["seek_count"] == 2

    def test_large_span_uses_per_frame_seek(self, monkeypatch) -> None:
        monkeypatch.setenv("X2ROBOT_AV_SEQUENTIAL_SPAN_MAX", "8")
        containers = _install_fake_av(monkeypatch, range(0, 64))
        decoder = X2RobotFrameDecoder(backend="av")

        frames = decoder._decode_av("/tmp/a.mp4", [10, 30])

        assert [int(frame[0, 0, 0]) for frame in frames] == [10, 30]
        assert containers[0].seek_calls == [10, 30]
        assert decoder._last_decode_profile["mode"] == "per_frame_seek"
        assert decoder._last_decode_profile["frame_span"] == 20


class TestDecoderCache:
    def test_torchcodec_decoder_cache_reuses_decoder(self, monkeypatch) -> None:
        created = []

        class _FakeFrames:
            def __init__(self, n: int) -> None:
                self._arr = np.zeros((n, 1, 1, 3), dtype=np.uint8)

            def permute(self, *args):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self._arr

        class _FakeResult:
            def __init__(self, n: int) -> None:
                self.data = _FakeFrames(n)

        class _FakeDecoder:
            def __init__(self, path: str) -> None:
                self.path = path

            def get_frames_at(self, frame_indices):
                return _FakeResult(len(frame_indices))

        decoder = X2RobotFrameDecoder(backend="torchcodec", cache_size=2)

        def _new(path):
            created.append(path)
            return _FakeDecoder(path)

        monkeypatch.setattr(decoder, "_new_torchcodec_decoder", _new)

        decoder.decode_frames("/tmp/a.mp4", [1])
        decoder.decode_frames("/tmp/a.mp4", [2])
        decoder.decode_frames("/tmp/b.mp4", [3])

        assert created == ["/tmp/a.mp4", "/tmp/b.mp4"]
        assert decoder._last_decode_profile["cache_hit"] is False

        decoder.decode_frames("/tmp/a.mp4", [4])
        assert created == ["/tmp/a.mp4", "/tmp/b.mp4"]
        assert decoder._last_decode_profile["cache_hit"] is True
