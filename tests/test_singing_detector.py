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
    WINDOW_SECONDS,
    SingingDetector,
    SingingTimeline,
    place_start,
    plan_windows,
)


def _seconds(n: float) -> np.ndarray:
    return np.zeros(int(n * SAMPLE_RATE), dtype=np.float32)


SR = SAMPLE_RATE


class TestPlanWindows:
    def test_short_segment_without_context_is_one_window(self):
        edges, starts = plan_windows(4 * SR, 0, 4 * SR)
        assert edges.tolist() == [0, 2 * SR, 4 * SR]  # two spans of at most 2.5 s
        assert starts == [0, 0]

    def test_spans_equal_and_at_most_hop(self):
        edges, _ = plan_windows(60 * SR, 0, 11 * SR)
        assert len(edges) == 6  # 11 s -> 5 spans of 2.2 s
        assert np.diff(edges) == pytest.approx([2.2 * SR] * 5)

    def test_windows_centred_on_spans_with_context(self):
        # 5 s segment at 10-15 s of a 30 s signal: spans 10-12.5 and 12.5-15 s
        edges, starts = plan_windows(30 * SR, 10 * SR, 15 * SR)
        assert edges.tolist() == [10 * SR, 12.5 * SR, 15 * SR]
        assert starts == [round(6.25 * SR), round(8.75 * SR)]

    def test_windows_moved_inside_the_signal(self):
        # segment at the very start and end of a 15 s signal
        _, starts = plan_windows(15 * SR, 0, 15 * SR)
        assert min(starts) == 0
        assert max(starts) == 5 * SR


class _FakeDetector(SingingDetector):
    """SingingDetector with a tiny label set and canned per-window scores."""

    def __init__(self, window_rows: list[dict[str, float]]):
        names = [*SINGING_LABELS, MUSIC_LABEL, SPEECH_LABEL, "Rain"]
        label2id = {label: i for i, label in enumerate(names)}
        self.singing_ids = [label2id[label] for label in SINGING_LABELS]
        self.music_id = label2id[MUSIC_LABEL]
        self.speech_id = label2id[SPEECH_LABEL]
        self._probs = np.zeros((len(window_rows), len(names)), dtype=np.float32)
        for row, scores in enumerate(window_rows):
            for name, p in scores.items():
                self._probs[row, label2id[name]] = p

    def window_probs(self, windows):
        assert len(windows) == len(self._probs), f"{len(windows)} windows, {len(self._probs)} canned rows"
        return self._probs


def _timeline(edges: list[float], scores: list[float]) -> SingingTimeline:
    return SingingTimeline(edges=np.array(edges, dtype=np.float64), scores=np.array(scores, dtype=np.float32))


class TestWindowScores:
    def test_music_without_speech_is_singing(self):
        tl = _FakeDetector([{MUSIC_LABEL: 0.95, SPEECH_LABEL: 0.01, "Singing": 0.07}]).timeline(_seconds(5), 30.0)
        assert tl.scores.tolist() == pytest.approx([0.95 * 0.99] * 2, abs=1e-3)
        assert tl.edges.tolist() == [30.0, 32.5, 35.0]

    def test_speech_over_music_is_not_singing(self):
        tl = _FakeDetector([{MUSIC_LABEL: 0.74, SPEECH_LABEL: 0.76}]).timeline(_seconds(2))
        assert tl.scores.tolist() == pytest.approx([0.74 * 0.24], abs=1e-3)

    def test_singing_class_alone_can_flag(self):
        tl = _FakeDetector([{"Female singing": 0.8, MUSIC_LABEL: 0.2, SPEECH_LABEL: 0.5}]).timeline(_seconds(2))
        assert tl.scores.tolist() == pytest.approx([0.8], abs=1e-3)

    def test_shared_windows_scored_once(self):
        # 15 s, no context: 6 spans, windows at 0, 0, 1.25, 3.75, 5, 5 s -> 4 distinct windows
        rows = [
            {MUSIC_LABEL: 0.0, SPEECH_LABEL: 0.9},
            {MUSIC_LABEL: 0.2, SPEECH_LABEL: 0.0},
            {MUSIC_LABEL: 0.5, SPEECH_LABEL: 0.0},
            {MUSIC_LABEL: 0.9, SPEECH_LABEL: 0.0},
        ]
        tl = _FakeDetector(rows).timeline(_seconds(15), 60.0)
        assert tl.scores.tolist() == pytest.approx([0.0, 0.0, 0.2, 0.5, 0.9, 0.9], abs=1e-3)
        assert tl.edges.tolist() == pytest.approx([60.0 + 2.5 * i for i in range(7)])

    def test_context_extends_the_signal_not_the_spans(self):
        captured = []

        class Recording(_FakeDetector):
            def window_probs(self, windows):
                captured.extend(len(w) for w in windows)
                return np.zeros((len(windows), len(self._probs[0])), dtype=np.float32)

        tl = Recording([{}]).timeline(_seconds(2), 100.0, before=_seconds(5), after=_seconds(5))
        assert tl.edges.tolist() == [100.0, 102.0]
        assert captured == [int(WINDOW_SECONDS * SAMPLE_RATE)]  # a full window of real audio


class TestTimelineMeanProb:
    def test_weighted_by_overlap(self):
        tl = _timeline([0.0, 4.0, 10.0], [1.0, 0.0])
        assert tl.mean_prob(0.0, 10.0) == pytest.approx(0.4)
        assert tl.mean_prob(2.0, 6.0) == pytest.approx(0.5)
        assert tl.mean_prob(5.0, 9.0) == 0.0

    def test_clipped_to_segment(self):
        tl = _timeline([10.0, 12.0, 14.0], [0.2, 0.8])
        assert tl.mean_prob(0.0, 100.0) == pytest.approx(0.5)

    def test_empty_interval_uses_nearest_span(self):
        tl = _timeline([10.0, 12.0, 14.0], [0.2, 0.8])
        assert tl.mean_prob(13.0, 13.0) == pytest.approx(0.8)
        assert tl.mean_prob(20.0, 21.0) == pytest.approx(0.8)
        assert tl.mean_prob(0.0, 1.0) == pytest.approx(0.2)


class TestTimelineSingingFraction:
    def test_share_inside_ranges(self):
        tl = _timeline([0.0, 4.0, 10.0], [0.9, 0.1])
        tl.singing = [(0.0, 4.0)]
        assert tl.singing_fraction(0.0, 10.0) == pytest.approx(0.4)
        assert tl.singing_fraction(0.0, 4.0) == 1.0

    def test_range_starting_inside_a_span(self):
        tl = _timeline([0.0, 5.0, 7.5], [0.1, 0.9])
        tl.singing = [(5.75, 7.5)]
        assert tl.singing_fraction(5.0, 5.25) == 0.0
        assert tl.singing_fraction(6.0, 7.0) == 1.0
        assert tl.singing_fraction(5.25, 6.25) == pytest.approx(0.5)

    def test_empty_interval_is_inside_or_not(self):
        tl = _timeline([0.0, 5.0, 7.5], [0.1, 0.9])
        tl.singing = [(5.75, 7.5)]
        assert tl.singing_fraction(5.5, 5.5) == 0.0
        assert tl.singing_fraction(6.0, 6.0) == 1.0
        assert tl.singing_fraction(9.0, 9.5) == 1.0  # past the segment: its nearest point

    def test_needs_ranges_decided(self):
        with pytest.raises(AssertionError):
            _timeline([0.0, 1.0], [0.9]).singing_fraction(0.0, 1.0)


class TestJsonlSingingFields:
    def _write(self, start=0.0, end=1.0, **kwargs) -> dict:
        from vad_transcribe_py.audio_transcriber import TranscribedSegment
        from vad_transcribe_py.cli import write_jsonl_segment

        buf = io.StringIO()
        write_jsonl_segment(TranscribedSegment(text="hi", start=start, end=end), buf, **kwargs)
        return json.loads(buf.getvalue())

    def test_null_without_timeline(self):
        record = self._write()
        assert record["singing_prob"] is None
        assert record["possible_singing"] is None

    def test_scored_over_the_line_span(self):
        tl = _timeline([0.0, 5.0, 10.0], [0.1, 0.93456])
        tl.singing = [(5.0, 10.0)]
        record = self._write(start=5.0, end=10.0, singing=tl)
        assert record["singing_prob"] == pytest.approx(0.93456)
        assert record["possible_singing"] is True
        assert self._write(start=0.0, end=5.0, singing=tl)["possible_singing"] is False

    def test_flag_follows_ranges_not_score(self):
        # a held span below the start threshold still counts as singing
        tl = _timeline([0.0, 1.0], [0.42])
        tl.singing = [(0.0, 1.0)]
        record = self._write(singing=tl)
        assert record["singing_prob"] == pytest.approx(0.42)
        assert record["possible_singing"] is True

    def test_most_of_the_line_must_be_singing(self):
        tl = _timeline([0.0, 4.0, 10.0], [0.9, 0.1])
        tl.singing = [(0.0, 4.0)]
        assert self._write(start=0.0, end=10.0, singing=tl)["possible_singing"] is False
        assert self._write(start=0.0, end=6.0, singing=tl)["possible_singing"] is True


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
        kwargs, stub_cls = self._run_main(
            monkeypatch, ["--flag-singing", "--singing-threshold", "0.7", "--singing-hold-threshold", "0.6"])
        assert isinstance(kwargs["singing_detector"], stub_cls)
        assert kwargs["singing_threshold"] == 0.7
        assert kwargs["singing_hold_threshold"] == 0.6

    def test_hold_above_threshold_rejected(self, monkeypatch):
        with pytest.raises(SystemExit):
            self._run_main(monkeypatch, ["--flag-singing", "--singing-hold-threshold", "0.6"])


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

        n_windows = 2 * BATCH_WINDOWS + 3  # more than two batches of windows
        probs = detector.window_probs([_seconds(10)] * n_windows)

        assert probs.shape == (n_windows, 3)
        assert max(batch_sizes) <= BATCH_WINDOWS
        assert sum(batch_sizes) == n_windows


class _TimelineDetector:
    """Returns canned timelines, one per call, in stream order; records the context it got."""

    def __init__(self, timelines: list[SingingTimeline]):
        self._timelines = iter(timelines)
        self.context: list[tuple[int, int]] = []

    def timeline(self, audio, start=0.0, before=None, after=None):
        self.context.append((len(before), len(after)))
        return next(self._timelines)


class _EmptyTranscriber:
    def transcribe(self, audio, start_offset=0.0):
        return []


def _tone(seconds: float, *pauses: tuple[float, float]) -> np.ndarray:
    """A steady tone, silent between each ``(begin, end)`` of ``pauses``."""
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    audio = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    for begin, end in pauses:
        audio[int(begin * SAMPLE_RATE):int(end * SAMPLE_RATE)] = 0.0
    return audio


class TestPlaceStart:
    def test_near_the_segment_start_moves_there(self):
        assert place_start(_tone(30, (4.0, 4.5)), 3.0, 0.0, 20.0) == 0.0

    def test_not_past_the_range_before_it(self):
        assert place_start(_tone(30), 2.5, 1.0, 20.0) == 2.5
        assert place_start(_tone(30, (8.0, 8.5)), 10.0, 9.0, 20.0) == 10.0

    def test_end_of_a_pause_before_or_after(self):
        assert place_start(_tone(30, (7.0, 7.5)), 10.0, 0.0, 20.0) == pytest.approx(7.5, abs=0.05)
        assert place_start(_tone(30, (12.0, 12.5)), 10.0, 0.0, 20.0) == pytest.approx(12.5, abs=0.05)

    def test_longest_pause_wins_over_a_nearer_one(self):
        audio = _tone(30, (7.0, 7.8), (9.5, 9.8))
        assert place_start(audio, 10.0, 0.0, 20.0) == pytest.approx(7.8, abs=0.05)

    def test_nearest_of_equally_long_pauses(self):
        audio = _tone(30, (6.0, 6.5), (11.0, 11.5), (13.0, 13.5))
        assert place_start(audio, 10.0, 0.0, 20.0) == pytest.approx(11.5, abs=0.05)

    def test_stays_without_a_usable_pause(self):
        assert place_start(_tone(30), 10.0, 0.0, 20.0) == 10.0
        assert place_start(_tone(30, (9.0, 9.1)), 10.0, 0.0, 20.0) == 10.0  # too short
        assert place_start(_tone(30, (15.5, 16.5)), 10.0, 0.0, 20.0) == 10.0  # too far
        assert place_start(_seconds(30), 10.0, 0.0, 20.0) == 10.0  # nothing louder than the rest

    def test_not_past_the_end_of_the_range(self):
        assert place_start(_tone(30, (12.0, 12.5)), 10.0, 0.0, 12.0) == 10.0


def _run_segments(timelines: list[SingingTimeline], audio: list[np.ndarray] | None = None, **kwargs):
    """Feed segments matching ``timelines`` through transcribe_vad_segment; return records and ranges.

    ``audio`` is each segment's audio, silence by default.
    """
    from vad_transcribe_py.cli import SingingTracker, transcribe_vad_segment
    from vad_transcribe_py.vad_processor import AudioSegment

    buf = io.StringIO()
    tracker = SingingTracker(_TimelineDetector(timelines), buf, **kwargs)
    for i, tl in enumerate(timelines):
        samples = audio[i] if audio is not None else _seconds(tl.end - tl.start)
        segment = AudioSegment(start=tl.start, audio=samples, duration_seconds=tl.end - tl.start)
        transcribe_vad_segment(segment, i, _EmptyTranscriber(), buf, singing=tracker)
    ranges = tracker.finish()
    records = [json.loads(line) for line in buf.getvalue().splitlines()]
    return records, ranges


def _events(records: list[dict]) -> list[tuple[str, int]]:
    return [(r["type"], r["timestamp_ms"]) for r in records]


def _spans(ranges) -> list[tuple[float, float]]:
    return [(s, e) for s, e, _ in ranges]


class TestSingingTracker:
    def test_start_and_end_inside_one_segment(self):
        records, ranges = _run_segments([_timeline([10.0, 15.0, 20.0, 25.0, 30.0], [0.1, 0.9, 0.8, 0.2])])
        assert _events(records) == [
            ("segment_start", 10000), ("singing_start", 15000), ("singing_end", 25000), ("segment_end", 30000),
        ]
        end = records[2]
        assert end["start_ms"] == 15000
        assert end["start_formatted"] == "00:00:15.000"
        assert end["singing_prob"] == pytest.approx(0.85)
        assert ranges == [(15.0, 25.0, pytest.approx(0.85))]

    def test_hold_threshold_keeps_wavering_song_together(self):
        tl = _timeline([0.0, 2.5, 5.0, 7.5, 10.0, 12.5], [0.6, 0.45, 0.42, 0.55, 0.3])
        _, ranges = _run_segments([tl])
        assert _spans(ranges) == [(0.0, 10.0)]

    def test_hold_score_alone_does_not_start(self):
        _, ranges = _run_segments([_timeline([0.0, 2.5, 5.0], [0.45, 0.45])])
        assert ranges == []

    def test_start_moves_back_over_hold_scores(self):
        tl = _timeline([0.0, 4.0, 6.0, 7.0, 12.0], [0.1, 0.4, 0.45, 0.6])
        records, ranges = _run_segments([tl])
        assert _events(records)[1] == ("singing_start", 4000)
        assert records[-1]["start_ms"] == 4000
        assert ranges == [(4.0, 12.0, pytest.approx((0.4 * 2 + 0.45 * 1 + 0.6 * 5) / 8))]
        assert tl.singing == [(4.0, 12.0)]

    def test_start_near_the_segment_start_moves_there(self):
        tl = _timeline([20.0, 22.0, 30.0], [0.1, 0.6])
        records, ranges = _run_segments([tl])
        assert _events(records)[1] == ("singing_start", 20000)
        assert ranges == [(20.0, 30.0, pytest.approx((0.1 * 2 + 0.6 * 8) / 10))]
        assert tl.singing == [(20.0, 30.0)]

    def test_start_moves_back_to_a_pause(self):
        tl = _timeline([100.0, 104.0, 108.0, 116.0], [0.1, 0.2, 0.6])
        records, ranges = _run_segments([tl], audio=[_tone(16, (5.0, 6.0))])
        assert _events(records)[1][0] == "singing_start"
        assert ranges == [(pytest.approx(106.0, abs=0.05), 116.0, pytest.approx((0.2 * 2 + 0.6 * 8) / 10, abs=0.01))]
        assert tl.singing == _spans(ranges)

    def test_start_moves_on_to_a_pause(self):
        # the opening span and part of the next are still talk
        tl = _timeline([100.0, 108.0, 110.0, 114.0, 118.0], [0.1, 0.5, 0.6, 0.8])
        records, ranges = _run_segments([tl], audio=[_tone(18, (10.5, 11.0))])
        assert _events(records)[1][0] == "singing_start"
        assert ranges == [(pytest.approx(111.0, abs=0.05), 118.0, pytest.approx((0.6 * 3 + 0.8 * 4) / 7, abs=0.01))]
        assert tl.singing == _spans(ranges)

    @pytest.mark.parametrize("pause", [(5.25, 5.75), (7.0, 7.45), (7.0, 7.5)])
    def test_start_does_not_move_into_the_last_span(self, pause):
        # a pause ending at or near the range's end would leave almost nothing of it
        edges = [0.608 + t for t in (0.0, 2.5, 5.0, 7.5, 10.0)]
        _, ranges = _run_segments([_timeline(edges, [0.1, 0.1, 0.6, 0.1])], audio=[_tone(10, pause)])
        assert ranges == [(pytest.approx(5.608), pytest.approx(8.108), pytest.approx(0.6))]

    def test_silence_at_the_segment_end_is_not_a_start(self):
        tl = _timeline([0.0, 5.0, 7.53], [0.1, 0.6])
        _, ranges = _run_segments([tl], audio=[_tone(7.53, (7.0, 7.53))])
        assert _spans(ranges) == [(5.0, 7.53)]

    def test_start_moves_back_only_to_the_last_low_score(self):
        tl = _timeline([0.0, 2.5, 5.0, 7.5, 10.0, 12.5], [0.6, 0.45, 0.3, 0.45, 0.6])
        _, ranges = _run_segments([tl])
        assert _spans(ranges) == [(0.0, 5.0), (7.5, 12.5)]
        assert tl.singing == [(0.0, 5.0), (7.5, 12.5)]

    def test_start_does_not_move_into_an_earlier_segment(self):
        records, ranges = _run_segments([
            _timeline([0.0, 5.0], [0.45]),
            _timeline([6.0, 8.0, 10.0], [0.45, 0.6]),
        ])
        assert _events(records) == [
            ("segment_start", 0), ("segment_end", 5000),
            ("segment_start", 6000), ("singing_start", 6000), ("segment_end", 10000), ("singing_end", 10000),
        ]
        assert _spans(ranges) == [(6.0, 10.0)]

    def test_no_hold_when_equal_to_threshold(self):
        tl = _timeline([0.0, 2.5, 5.0, 7.5], [0.6, 0.45, 0.6])
        _, ranges = _run_segments([tl], threshold=0.5, hold_threshold=0.5)
        assert _spans(ranges) == [(0.0, 2.5), (5.0, 7.5)]

    def test_hold_above_threshold_rejected(self):
        from vad_transcribe_py.cli import SingingTracker

        with pytest.raises(ValueError):
            SingingTracker(_TimelineDetector([]), io.StringIO(), threshold=0.5, hold_threshold=0.6)

    def test_range_continues_across_segment_gap(self):
        timelines = [
            _timeline([0.0, 5.0, 10.0], [0.1, 0.9]),
            _timeline([12.0, 20.0], [0.45]),
            _timeline([25.0, 30.0, 40.0], [0.8, 0.1]),
        ]
        records, ranges = _run_segments(timelines)
        assert [tl.singing for tl in timelines] == [[(5.0, 10.0)], [(12.0, 20.0)], [(25.0, 30.0)]]
        assert _events(records) == [
            ("segment_start", 0), ("singing_start", 5000), ("segment_end", 10000),
            ("segment_start", 12000), ("segment_end", 20000),
            ("segment_start", 25000), ("singing_end", 30000), ("segment_end", 40000),
        ]
        assert _spans(ranges) == [(5.0, 30.0)]

    def test_end_at_segment_boundary_written_before_next_segment(self):
        records, ranges = _run_segments([
            _timeline([0.0, 5.0, 10.0], [0.1, 0.9]),
            _timeline([30.0, 40.0], [0.2]),
        ])
        assert _events(records) == [
            ("segment_start", 0), ("singing_start", 5000), ("segment_end", 10000),
            ("singing_end", 10000), ("segment_start", 30000), ("segment_end", 40000),
        ]
        assert _spans(ranges) == [(5.0, 10.0)]

    def test_open_range_closed_by_finish(self):
        records, ranges = _run_segments([_timeline([0.0, 5.0, 10.0], [0.1, 0.9])])
        assert _events(records)[-1] == ("singing_end", 10000)
        assert _spans(ranges) == [(5.0, 10.0)]

    def test_no_singing(self):
        records, ranges = _run_segments([_timeline([0.0, 10.0], [0.2])])
        assert _events(records) == [("segment_start", 0), ("segment_end", 10000)]
        assert ranges == []

    def test_threshold_applies(self):
        _, ranges = _run_segments([_timeline([0.0, 10.0], [0.4])], threshold=0.3, hold_threshold=0.3)
        assert _spans(ranges) == [(0.0, 10.0)]

    def test_segment_start_has_no_singing_fields(self):
        records, _ = _run_segments([_timeline([0.0, 10.0], [0.9])])
        assert "singing_prob" not in records[0]

    def test_without_tracker(self):
        from vad_transcribe_py.cli import transcribe_vad_segment
        from vad_transcribe_py.vad_processor import AudioSegment

        buf = io.StringIO()
        transcribe_vad_segment(AudioSegment(start=0.0, audio=_seconds(1), duration_seconds=1.0), 0, _EmptyTranscriber(), buf)
        assert [json.loads(line)["type"] for line in buf.getvalue().splitlines()] == ["segment_start", "segment_end"]


class TestSingingContext:
    def _tracker(self):
        from vad_transcribe_py.cli import SingingTracker

        detector = _TimelineDetector([_timeline([0.0, 1.0], [0.0])] * 10)
        return SingingTracker(detector, io.StringIO()), detector

    def _feed(self, tracker, seconds: float, chunk: float = 0.5):
        for i in range(int(seconds / chunk)):
            tracker.feed(_seconds(chunk), i * chunk)

    def test_half_a_window_each_side(self):
        from vad_transcribe_py.vad_processor import AudioSegment

        tracker, detector = self._tracker()
        self._feed(tracker, 30.0)
        tracker.score(AudioSegment(start=10.0, audio=_seconds(4), duration_seconds=4.0))
        assert detector.context == [(5 * SAMPLE_RATE, 5 * SAMPLE_RATE)]

    def test_limited_to_audio_received(self):
        from vad_transcribe_py.vad_processor import AudioSegment

        tracker, detector = self._tracker()
        self._feed(tracker, 16.0)  # 2 s after the segment so far
        tracker.score(AudioSegment(start=3.0, audio=_seconds(11), duration_seconds=11.0))
        assert detector.context == [(3 * SAMPLE_RATE, 2 * SAMPLE_RATE)]

    def test_no_trailing_context_once_its_audio_is_gone(self):
        from vad_transcribe_py.vad_processor import AudioSegment

        # buffer holds 70-100 s; a segment cut back to end at 68 s must not get 70-73 s glued on
        tracker, detector = self._tracker()
        self._feed(tracker, 100.0)
        tracker.score(AudioSegment(start=40.0, audio=_seconds(28), duration_seconds=28.0))
        assert detector.context == [(0, 0)]

    def test_trailing_context_survives_float_drift(self):
        from vad_transcribe_py.vad_processor import AudioSegment

        # the buffer starts exactly where the segment ends, up to float error
        # from accumulated timestamps
        tracker, detector = self._tracker()
        self._feed(tracker, 100.0)
        buffer_start = tracker._buffer_end - tracker._buffered / SAMPLE_RATE
        end = buffer_start - 1e-11
        tracker.score(AudioSegment(start=end - 20.0, audio=_seconds(20), duration_seconds=20.0))
        assert detector.context == [(0, 5 * SAMPLE_RATE)]

    def test_buffer_keeps_only_recent_audio(self):
        from vad_transcribe_py.vad_processor import AudioSegment

        tracker, detector = self._tracker()
        self._feed(tracker, 100.0)
        assert tracker._buffered <= (tracker.CONTEXT_SECONDS + 0.5) * SAMPLE_RATE
        tracker.score(AudioSegment(start=10.0, audio=_seconds(4), duration_seconds=4.0))
        assert detector.context == [(0, 0)]  # long gone from the buffer
