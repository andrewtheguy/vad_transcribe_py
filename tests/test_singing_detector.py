"""Tests for singing detection (no model download: the classifier is stubbed)."""

import io
import json

import numpy as np
import pytest

from vad_transcribe_py.singing_detector import (
    DEFAULT_SINGING_THRESHOLD,
    MUSIC_LABEL,
    SAMPLE_RATE,
    SINGING_LABELS,
    SPEECH_LABEL,
    SingingDetector,
    SingingScore,
    split_windows,
)


def _seconds(n: float) -> np.ndarray:
    return np.zeros(int(n * SAMPLE_RATE), dtype=np.float32)


class TestSplitWindows:
    def test_short_audio_is_one_window(self):
        windows = split_windows(_seconds(4))
        assert len(windows) == 1
        assert len(windows[0]) == 4 * SAMPLE_RATE

    def test_exactly_one_window(self):
        assert len(split_windows(_seconds(10))) == 1

    def test_long_audio_overlaps_and_covers_end(self):
        audio = np.arange(int(23 * SAMPLE_RATE), dtype=np.float32)
        windows = split_windows(audio)
        # starts at 0, 5, 10 s, plus one aligned to the end (13 s)
        assert len(windows) == 4
        assert all(len(w) == 10 * SAMPLE_RATE for w in windows)
        assert windows[-1][-1] == audio[-1]

    def test_short_tail_is_dropped(self):
        # 21 s: windows at 0, 5, 10 end at 20 s; the 1 s tail is under the minimum
        windows = split_windows(_seconds(21))
        assert len(windows) == 3


class _FakeDetector(SingingDetector):
    """SingingDetector with a tiny label set and canned per-window scores."""

    def __init__(self, window_rows: list[dict[str, float]]):
        names = [*SINGING_LABELS, MUSIC_LABEL, SPEECH_LABEL, "Rain"]
        self.labels = dict(enumerate(names))
        label2id = {label: i for i, label in self.labels.items()}
        self.singing_ids = [label2id[label] for label in SINGING_LABELS]
        self.music_id = label2id[MUSIC_LABEL]
        self.speech_id = label2id[SPEECH_LABEL]
        self.top_k = 3
        self._probs = np.zeros((len(window_rows), len(names)), dtype=np.float32)
        for row, scores in enumerate(window_rows):
            for name, p in scores.items():
                self._probs[row, label2id[name]] = p

    def window_probs(self, audio):
        return self._probs


class TestSingingScore:
    def test_music_without_speech_is_singing(self):
        score = _FakeDetector([{MUSIC_LABEL: 0.95, SPEECH_LABEL: 0.01, "Singing": 0.07}]).score(_seconds(5))
        assert score.singing_prob == pytest.approx(0.95 * 0.99, abs=1e-3)
        assert score.singing_class_prob == pytest.approx(0.07, abs=1e-3)
        assert score.is_singing()

    def test_speech_over_music_is_not_singing(self):
        score = _FakeDetector([{MUSIC_LABEL: 0.74, SPEECH_LABEL: 0.76}]).score(_seconds(5))
        assert score.singing_prob == pytest.approx(0.74 * 0.24, abs=1e-3)
        assert not score.is_singing()

    def test_singing_class_alone_can_flag(self):
        score = _FakeDetector([{"Female singing": 0.8, MUSIC_LABEL: 0.2, SPEECH_LABEL: 0.5}]).score(_seconds(5))
        assert score.singing_prob == pytest.approx(0.8, abs=1e-3)

    def test_mean_over_windows_and_max(self):
        rows = [
            {MUSIC_LABEL: 0.9, SPEECH_LABEL: 0.0},
            {MUSIC_LABEL: 0.0, SPEECH_LABEL: 0.9},
            {MUSIC_LABEL: 0.0, SPEECH_LABEL: 0.9},
        ]
        score = _FakeDetector(rows).score(_seconds(20))
        assert score.singing_prob == pytest.approx(0.3, abs=1e-3)
        assert score.singing_prob_max == pytest.approx(0.9, abs=1e-3)
        assert not score.is_singing()

    def test_top_labels_sorted(self):
        score = _FakeDetector([{MUSIC_LABEL: 0.9, "Rain": 0.5, SPEECH_LABEL: 0.1}]).score(_seconds(5))
        assert [name for name, _ in score.top_labels] == [MUSIC_LABEL, "Rain", SPEECH_LABEL]


class TestJsonlSingingFields:
    def _write(self, **kwargs) -> dict:
        from vad_transcribe_py.audio_transcriber import TranscribedSegment
        from vad_transcribe_py.cli import write_jsonl_segment

        buf = io.StringIO()
        write_jsonl_segment(TranscribedSegment(text="hi", start=0.0, end=1.0), buf, **kwargs)
        return json.loads(buf.getvalue())

    def test_null_without_score(self):
        record = self._write()
        assert record["singing_prob"] is None
        assert record["possible_singing"] is None

    def test_flagged(self):
        score = SingingScore(singing_prob=0.93456, singing_prob_max=0.95, singing_class_prob=0.1,
                             music_prob=0.94, speech_prob=0.01)
        record = self._write(singing=score)
        assert record["singing_prob"] == 0.93456
        assert record["possible_singing"] is True

    def test_prob_not_rounded_against_flag(self):
        score = SingingScore(singing_prob=0.4999, singing_prob_max=0.4999, singing_class_prob=0.1,
                             music_prob=0.5, speech_prob=0.0)
        record = self._write(singing=score)
        assert record["singing_prob"] == 0.4999
        assert record["possible_singing"] is False

    def test_threshold_applies(self):
        score = SingingScore(singing_prob=0.4, singing_prob_max=0.4, singing_class_prob=0.1,
                             music_prob=0.5, speech_prob=0.2)
        assert self._write(singing=score)["possible_singing"] is (0.4 >= DEFAULT_SINGING_THRESHOLD)
        assert self._write(singing=score, singing_threshold=0.3)["possible_singing"] is True


class TestFlagSingingArg:
    class _StubTranscriber:
        hard_limit_seconds = 60.0
        soft_limit_seconds = 6.0
        min_silence_duration_ms = 2000

    def _run_main(self, monkeypatch, argv):
        from vad_transcribe_py import cli, singing_detector

        captured: dict = {}

        def fake_stream(*_args, **kwargs):
            captured.update(kwargs)
            return 0

        class StubDetector:
            def __init__(self, device=None):
                self.device = device

        monkeypatch.setattr(singing_detector, "SingingDetector", StubDetector)
        monkeypatch.setattr(cli, "create_transcriber", lambda *a, **k: self._StubTranscriber())
        monkeypatch.setattr(cli, "stream_transcribe_stdin_with_vad", fake_stream)
        monkeypatch.setattr("sys.argv", ["vad-transcribe-py", "transcribe", "--stdin", *argv])
        cli.main()
        return captured, StubDetector

    def test_off_by_default(self, monkeypatch):
        kwargs, _ = self._run_main(monkeypatch, [])
        assert kwargs["singing_detector"] is None
        assert kwargs["singing_threshold"] == DEFAULT_SINGING_THRESHOLD

    def test_flag_builds_detector(self, monkeypatch):
        kwargs, stub_cls = self._run_main(monkeypatch, ["--flag-singing", "--singing-threshold", "0.7"])
        assert isinstance(kwargs["singing_detector"], stub_cls)
        assert kwargs["singing_threshold"] == 0.7


class TestSingingRanges:
    def test_merges_consecutive_flagged_segments(self):
        from vad_transcribe_py.cli import singing_ranges

        flags = [
            (0.0, 5.0, False),
            (27.8, 32.8, True),
            (33.0, 66.0, False),
            (500.0, 505.0, True),
            (506.0, 511.0, True),
            (551.0, 557.0, True),
            (687.0, 719.0, False),
        ]
        assert singing_ranges(flags) == [(27.8, 32.8, 1), (500.0, 557.0, 3)]

    def test_none_flagged(self):
        from vad_transcribe_py.cli import singing_ranges

        assert singing_ranges([(0.0, 5.0, False)]) == []
        assert singing_ranges([]) == []


class TestWindowBatching:
    def test_windows_scored_in_bounded_batches(self):
        import torch
        from types import SimpleNamespace

        from vad_transcribe_py.singing_detector import BATCH_WINDOWS

        batch_sizes: list[int] = []

        def extractor(windows, sampling_rate, return_tensors):
            return {"input_values": torch.zeros(len(windows), 4)}

        def model(input_values):
            batch_sizes.append(input_values.shape[0])
            return SimpleNamespace(logits=torch.zeros(input_values.shape[0], 3))

        detector = SingingDetector.__new__(SingingDetector)
        detector.feature_extractor = extractor
        detector.model = model
        detector.device = "cpu"

        audio = _seconds(5 * (2 * BATCH_WINDOWS + 3) + 5)  # more than two batches of windows
        n_windows = len(split_windows(audio))
        probs = detector.window_probs(audio)

        assert probs.shape == (n_windows, 3)
        assert max(batch_sizes) <= BATCH_WINDOWS
        assert sum(batch_sizes) == n_windows


class TestSegmentStartSingingFields:
    class _EmptyTranscriber:
        def transcribe(self, audio, start_offset=0.0):
            return []

    class _Detector:
        def score(self, audio):
            return SingingScore(singing_prob=0.9, singing_prob_max=0.9, singing_class_prob=0.1,
                                music_prob=0.9, speech_prob=0.0)

    def test_flag_kept_when_backend_returns_no_text(self):
        from vad_transcribe_py.cli import transcribe_vad_segment
        from vad_transcribe_py.vad_processor import AudioSegment

        segment = AudioSegment(start=10.0, audio=_seconds(5), duration_seconds=5.0)
        buf = io.StringIO()
        flagged = transcribe_vad_segment(segment, 0, self._EmptyTranscriber(), buf,
                                         singing_detector=self._Detector())
        records = [json.loads(line) for line in buf.getvalue().splitlines()]

        assert flagged is True
        assert [r["type"] for r in records] == ["segment_start", "segment_end"]
        assert records[0]["singing_prob"] == 0.9
        assert records[0]["possible_singing"] is True
        assert "singing_prob" not in records[1]

    def test_null_without_detector(self):
        from vad_transcribe_py.cli import transcribe_vad_segment
        from vad_transcribe_py.vad_processor import AudioSegment

        buf = io.StringIO()
        transcribe_vad_segment(AudioSegment(start=0.0, audio=_seconds(1), duration_seconds=1.0), 0, self._EmptyTranscriber(), buf)
        start = json.loads(buf.getvalue().splitlines()[0])
        assert start["singing_prob"] is None
        assert start["possible_singing"] is None
