import argparse
import json
import logging
import os
import signal as os_signal
import subprocess
import sys
import threading
import uuid
from collections import deque
from typing import IO, TYPE_CHECKING

from dotenv import load_dotenv

import numpy as np
import numpy.typing as npt
from scipy import signal

from vad_transcribe_py.audio_transcriber import (
    TARGET_SAMPLE_RATE,
    ffmpeg_stream_float32,
    stream_stdin_wav,
    get_window_size_samples,
    create_transcriber,
    TranscribedSegment,
    AudioTranscriber,
)
from vad_transcribe_py._utils import clip_repetitive_text_with_patterns
from vad_transcribe_py.vad_processor import (
    SpeechDetector,
    AudioSegment,
    DEFAULT_HARD_LIMIT_SECONDS,
    DEFAULT_MIN_SPEECH_SECONDS,
    DEFAULT_SOFT_LIMIT_SECONDS,
    DEFAULT_SPEECH_THRESHOLD,
    DEFAULT_MIN_SILENCE_DURATION_MS,
    DEFAULT_LOOK_BACK_SECONDS,
)
from vad_transcribe_py.file_lock import acquire_lock, LockError
from vad_transcribe_py.singing_detector import (
    DEFAULT_SINGING_HOLD_THRESHOLD,
    DEFAULT_SINGING_MODEL,
    DEFAULT_SINGING_THRESHOLD,
    WINDOW_SECONDS,
    place_start,
)

if TYPE_CHECKING:
    from vad_transcribe_py.singing_detector import SingingDetector, SingingTimeline

logger = logging.getLogger(__name__)

TRANSCRIBE_BACKENDS = (
    'whisper', 'moonshine', 'qwen-asr-rs', 'qwen-asr-mlx',
    'glm-asr', 'glm-asr-mlx', 'nemotron-asr', 'cohere-transcribe', 'nvidia-whisper',
)


def speech_threshold_arg(value: str) -> float:
    """argparse type for a VAD speech threshold in [0.0, 1.0]."""
    threshold = float(value)
    if not 0.0 <= threshold <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0.0 and 1.0, got {value}")
    return threshold


def add_vad_arguments(parser: argparse.ArgumentParser) -> None:
    """Add common VAD arguments to a parser."""
    parser.add_argument('--min-speech-seconds', type=float, default=DEFAULT_MIN_SPEECH_SECONDS,
                        help=f'Minimum speech duration in seconds (default: {DEFAULT_MIN_SPEECH_SECONDS})')
    parser.add_argument('--soft-limit-seconds', type=float, default=DEFAULT_SOFT_LIMIT_SECONDS,
                        help='Earliest point at which a segment that reaches the hard limit may be cut; '
                             'the cut goes at the longest pause between soft and hard limit '
                             f'(default: {DEFAULT_SOFT_LIMIT_SECONDS})')
    parser.add_argument('--hard-limit-seconds', type=float, default=DEFAULT_HARD_LIMIT_SECONDS,
                        help=f'Maximum speech segment duration in seconds (default: {DEFAULT_HARD_LIMIT_SECONDS})')
    parser.add_argument('--speech-threshold', type=speech_threshold_arg, default=DEFAULT_SPEECH_THRESHOLD,
                        help=f'VAD speech detection threshold 0.0-1.0 (default: {DEFAULT_SPEECH_THRESHOLD})')
    parser.add_argument('--min-silence-duration-ms', type=int, default=DEFAULT_MIN_SILENCE_DURATION_MS,
                        help=f'Minimum silence duration in ms to end segment (default: {DEFAULT_MIN_SILENCE_DURATION_MS})')
    parser.add_argument('--look-back-seconds', type=float, default=DEFAULT_LOOK_BACK_SECONDS,
                        help=f'Look-back buffer in seconds for segment start (default: {DEFAULT_LOOK_BACK_SECONDS})')


def get_vad_params(args: argparse.Namespace) -> dict[str, float | int]:
    """Extract VAD parameters from parsed arguments."""
    return {
        "min_speech_seconds": args.min_speech_seconds,
        "soft_limit_seconds": args.soft_limit_seconds,
        "hard_limit_seconds": args.hard_limit_seconds,
        "speech_threshold": args.speech_threshold,
        "min_silence_duration_ms": args.min_silence_duration_ms,
        "look_back_seconds": args.look_back_seconds,
    }


def format_timestamp(seconds: float, include_decimals: bool = True) -> str:
    if include_decimals:
        milliseconds = round(seconds * 1000)
        minutes_remaining, remaining_milliseconds = divmod(milliseconds, 60000)
        hours, minutes = divmod(minutes_remaining, 60)
        remaining_seconds = f"{remaining_milliseconds:05d}"
        remaining_seconds = remaining_seconds[:-3] + '.' + remaining_seconds[-3:]
        return f"{hours:02d}:{minutes:02d}:{remaining_seconds}"
    else:
        rounded_seconds = round(seconds)
        minutes_remaining, remaining_seconds = divmod(rounded_seconds, 60)
        hours, minutes = divmod(minutes_remaining, 60)
        return f"{hours:02d}:{minutes:02d}:{remaining_seconds:02d}"



def is_url(path: str) -> bool:
    """Check if the path is a URL."""
    return path.startswith(('http://', 'https://', 'rtmp://', 'rtsp://'))


def get_audio_duration(audio_source: str) -> float | None:
    """
    Get audio duration in seconds using ffprobe.

    Returns None if duration cannot be determined (e.g., live stream).
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", audio_source],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    duration_str = result.stdout.strip()
    if not duration_str or duration_str == "N/A":
        return None
    return float(duration_str)


def get_audio_properties(audio_source: str) -> dict[str, int]:
    """
    Get audio properties (sample rate and channels) using ffprobe.

    Returns:
        dict with 'sample_rate' (int) and 'channels' (int)
    """
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate,channels",
         "-of", "json", audio_source],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    data = json.loads(result.stdout)
    if not data.get("streams"):
        raise ValueError("No audio stream found in source")

    stream = data["streams"][0]
    return {
        "sample_rate": int(stream["sample_rate"]),
        "channels": int(stream["channels"]),
    }


def resample_to_16k(audio: np.ndarray, orig_sr: int) -> np.ndarray:
    """
    Resample mono audio to 16kHz for VAD processing.

    Args:
        audio: Float32 mono audio array
        orig_sr: Original sample rate

    Returns:
        Float32 mono audio at 16kHz
    """
    # If already 16kHz, return as-is
    if orig_sr == TARGET_SAMPLE_RATE:
        return audio.astype(np.float32)

    # Resample to 16kHz using scipy
    num_output_samples = int(len(audio) * TARGET_SAMPLE_RATE / orig_sr)
    resampled = np.asarray(signal.resample(audio, num_output_samples))
    return resampled.astype(np.float32)


def validate_audio_source(audio_source: str) -> None:
    """
    Validate audio source (file or URL).

    Raises:
        ValueError: If source is invalid or is a live stream
    """
    if not is_url(audio_source) and not os.path.exists(audio_source):
        raise ValueError(f"File does not exist: {audio_source}")

    logger.info("Checking audio source: %s", audio_source)
    duration = get_audio_duration(audio_source)

    if duration is None:
        raise ValueError(
            "Cannot determine audio duration. Live streams are not supported. "
            "Please provide a file or URL with fixed duration."
        )

    logger.info("Audio duration: %.2fs", duration)


def save_audio_segment(
    segment: AudioSegment,
    output_dir: str,
    index: int,
    original_audio: np.ndarray | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
    output_format: str = "opus",
) -> str:
    """
    Save audio segment to file using ffmpeg.

    If original_audio is provided, encode from that (preserving quality).
    Otherwise fall back to segment.audio (16kHz VAD audio).

    Args:
        segment: AudioSegment with timing info
        output_dir: Directory to save the file
        index: Segment index for filename
        original_audio: Optional float32 array at original sample rate/channels
        sample_rate: Sample rate of original_audio (default: 16kHz)
        channels: Number of channels in original_audio (default: 1)
        output_format: Output format - "opus" (16kbps) or "wav" (default: opus)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Create filename with start and end in milliseconds
    assert segment.duration_seconds is not None
    start_ms = int(segment.start * 1000)
    end_ms = int((segment.start + segment.duration_seconds) * 1000)
    filename = f"segment_{index:04d}_{start_ms}ms_{end_ms}ms.{output_format}"
    output_path = os.path.join(output_dir, filename)

    # Determine audio source and format
    if original_audio is not None:
        # Use original quality audio (float32)
        audio_to_encode = original_audio
        ar = sample_rate
        ac = channels
    else:
        # Fall back to VAD audio (float32)
        audio_to_encode = segment.audio
        ar = TARGET_SAMPLE_RATE
        ac = 1

    # Build ffmpeg command based on output format
    command = [
        "ffmpeg", "-y",
        "-f", "f32le",
        "-ar", str(ar),
        "-ac", str(ac),
        "-i", "pipe:0",
    ]

    if output_format == "opus":
        # Opus 16kbps with voip optimization for speech
        command.extend([
            "-c:a", "libopus",
            "-b:a", "16k",
            "-application", "voip",
        ])
    elif output_format == "wav":
        # WAV preserves exact sample rate (useful for testing)
        command.extend([
            "-c:a", "pcm_s16le",
        ])
    else:
        raise ValueError(f"Unsupported output format: {output_format}")

    command.extend(["-loglevel", "error", output_path])

    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    _, stderr = process.communicate(input=audio_to_encode.tobytes())

    if process.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {stderr.decode()}")

    return output_path


def singing_fields(singing: "SingingTimeline | None", start: float, end: float) -> dict[str, float | bool | None]:
    """JSONL singing fields for ``[start, end]``.

    Null without a timeline; else the mean score over the interval and whether
    most of it lies inside a singing range.
    """
    if singing is None:
        return {"singing_prob": None, "possible_singing": None}
    return {
        "singing_prob": singing.mean_prob(start, end),
        "possible_singing": singing.singing_fraction(start, end) >= 0.5,
    }


def write_jsonl_segment(
    segment: TranscribedSegment,
    output_file: IO[str],
    clip_repetitions: bool = False,
    singing: "SingingTimeline | None" = None,
) -> None:
    """Write a single transcription segment as JSONL to the output file.

    When ``clip_repetitions`` is True, the tail of a heavily-repetitive transcript
    line is truncated after the first copy of the repeating pattern and replaced
    with an ``(indistinguishable speech)`` placeholder. The meaningful prefix is
    preserved.

    ``singing`` is the singing timeline of the VAD segment this transcript came
    from (``--flag-singing``), with its singing ranges decided. ``singing_prob``
    is its mean score over the line's own start and end; ``possible_singing``
    is whether most of the line lies inside a singing range. Without it, both
    are written as null.
    """
    text = segment.text
    repetition_patterns_clipped: list[str] = []
    if clip_repetitions:
        text, repetition_patterns_clipped = clip_repetitive_text_with_patterns(segment.text)

    line = json.dumps({
        "type": "transcript",
        "id": str(uuid.uuid7()),
        "start_ms": round(segment.start * 1000),
        "start_formatted": format_timestamp(segment.start),
        "text": text,
        "end_ms": round(segment.end * 1000),
        "end_formatted": format_timestamp(segment.end),
        "prompt_retry": segment.prompt_retry,
        "repetition_patterns_clipped": repetition_patterns_clipped,
        **singing_fields(singing, segment.start, segment.end),
    }, ensure_ascii=False)
    output_file.write(line + "\n")
    output_file.flush()


def write_jsonl_marker(event: str, output_file: IO[str]) -> None:
    """Write a stream marker (stream_start or stream_end) as JSONL."""
    line = json.dumps({"type": event}, ensure_ascii=False)
    output_file.write(line + "\n")
    output_file.flush()


def write_jsonl_boundary(
    event: str,
    timestamp: float,
    output_file: IO[str],
    extra: dict[str, float | str | bool | None] | None = None,
) -> None:
    """Write a segment boundary event as JSONL.

    Args:
        event: "segment_start" or "segment_end"
        timestamp: The timestamp of the boundary in seconds
        output_file: File object to write to
        extra: Additional fields for the record
    """
    line = json.dumps({
        "type": event,
        "timestamp_ms": round(timestamp * 1000),
        "timestamp_formatted": format_timestamp(timestamp),
        **(extra or {}),
    }, ensure_ascii=False)
    output_file.write(line + "\n")
    output_file.flush()


class SingingTracker:
    """Score VAD segments for singing and write ``singing_start`` / ``singing_end`` records.

    Each segment is scored in short spans (see ``singing_detector``), with the
    stream audio around it as window context: ``feed`` every chunk of audio
    the VAD sees, and keep the last ``CONTEXT_SECONDS`` of it.

    A range opens at a span scoring at least ``threshold`` and stays open
    while spans score at least ``hold_threshold``, so a song whose score
    wavers around the threshold stays one range. Its start is then moved back
    over the spans before it that score at least ``hold_threshold`` too, so a
    song that begins below the threshold is marked from where it begins. That
    stops at the start of the segment, as the records of earlier ones are
    already written. Last, the start is placed by the audio itself, at the
    segment's start or the end of a pause (see ``place_start``). A range also
    stays open across the gap between VAD segments while the end of one and the
    start of the next both hold, so a song broken up by pauses or instrumental
    bars is one range. A range's ``singing_end`` is therefore written once the audio after
    it has been scored (the next segment, or the end of the stream), and
    repeats the range's start.
    """

    CONTEXT_SECONDS = 30.0
    """Stream audio kept for context: covers the 5 s before a segment of up to about 20 s."""

    def __init__(self, detector: "SingingDetector", output_file: IO[str],
                 threshold: float = DEFAULT_SINGING_THRESHOLD,
                 hold_threshold: float = DEFAULT_SINGING_HOLD_THRESHOLD):
        if hold_threshold > threshold:
            raise ValueError(f"hold threshold {hold_threshold} is above the threshold {threshold}")
        self.detector = detector
        self.output_file = output_file
        self.threshold = threshold
        self.hold_threshold = hold_threshold
        self.ranges: list[tuple[float, float, float]] = []
        """Closed ranges as (start, end, duration-weighted mean score)."""
        self._open_start: float | None = None
        self._open_end = 0.0
        self._weighted = 0.0
        self._duration = 0.0
        self._chunks: deque[npt.NDArray[np.float32]] = deque()
        self._buffered = 0
        self._buffer_end = 0.0

    def feed(self, audio: npt.NDArray[np.float32], start: float) -> None:
        """Keep stream audio beginning ``start`` seconds in, for window context."""
        self._chunks.append(audio)
        self._buffered += len(audio)
        self._buffer_end = start + len(audio) / TARGET_SAMPLE_RATE
        keep = int(self.CONTEXT_SECONDS * TARGET_SAMPLE_RATE)
        while self._buffered - len(self._chunks[0]) >= keep:
            self._buffered -= len(self._chunks.popleft())

    def _context(self, segment: AudioSegment) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
        """Up to half a window of buffered stream audio before and after the segment."""
        empty = np.zeros(0, dtype=np.float32)
        if not self._chunks:
            return empty, empty
        assert segment.duration_seconds is not None
        buffer = np.concatenate(self._chunks)
        buffer_start = self._buffer_end - len(buffer) / TARGET_SAMPLE_RATE
        half = WINDOW_SECONDS / 2

        def offset(t: float) -> int:
            # In samples, so float drift in the accumulated timestamps cancels out.
            return round((t - buffer_start) * TARGET_SAMPLE_RATE)

        def index(t: float) -> int:
            return min(max(offset(t), 0), len(buffer))

        seg_end = segment.start + segment.duration_seconds
        before = buffer[index(segment.start - half):index(segment.start)]
        # A segment cut back from the hard limit can end before the buffer
        # begins; the audio right after it is gone, so it gets none.
        after = buffer[index(seg_end):index(seg_end + half)] if offset(seg_end) >= 0 else empty
        return before, after

    def score(self, segment: AudioSegment) -> "SingingTimeline":
        """Score a segment and close the open range if the segment does not continue it.

        Call before the segment's ``segment_start`` record, so the ``singing_end``
        of a range that ended with the previous segment comes first.
        """
        before, after = self._context(segment)
        timeline = self.detector.timeline(segment.audio, segment.start, before, after)
        if self._open_start is not None and timeline.scores[0] < self.hold_threshold:
            self._close()
        return timeline

    def write_events(self, timeline: "SingingTimeline", audio: npt.NDArray[np.float32]) -> None:
        """Decide the singing spans of a scored segment and write the starts and ends inside it.

        ``audio`` is the segment's audio, used to place the starts.
        """
        edges, scores = timeline.edges, timeline.scores
        timeline.singing = []
        earliest = timeline.start
        for i, score in enumerate(scores):
            first = i
            if self._open_start is None:
                if score < self.threshold:
                    continue
                while first > 0 and scores[first - 1] >= self.hold_threshold:
                    first -= 1
                last = i
                while last + 1 < len(scores) and scores[last + 1] >= self.hold_threshold:
                    last += 1
                self._open_start = start = timeline.start + place_start(
                    audio,
                    float(edges[first]) - timeline.start,
                    earliest - timeline.start,
                    float(edges[last + 1]) - timeline.start,
                )
                self._weighted = self._duration = 0.0
                first = 0  # the start may have moved before the first span that holds
                write_jsonl_boundary("singing_start", start, self.output_file)
                logger.info("[SINGING] Singing started at %s", format_timestamp(start))
            elif score < self.hold_threshold:
                timeline.singing.append((max(self._open_start, timeline.start), self._open_end))
                self._close()
                earliest = float(edges[i])
                continue
            for j in range(first, i + 1):
                lo, hi = float(edges[j]), float(edges[j + 1])
                inside = max(0.0, hi - max(lo, self._open_start))
                self._weighted += float(scores[j]) * inside
                self._duration += inside
            self._open_end = float(edges[i + 1])
        if self._open_start is not None:
            timeline.singing.append((max(self._open_start, timeline.start), self._open_end))

    def finish(self) -> list[tuple[float, float, float]]:
        """Close a range still open at the end of the audio; return all ranges."""
        if self._open_start is not None:
            self._close()
        return self.ranges

    def _close(self) -> None:
        assert self._open_start is not None
        start, end = self._open_start, self._open_end
        prob = self._weighted / self._duration if self._duration > 0 else 0.0
        self._open_start = None
        self.ranges.append((start, end, prob))
        write_jsonl_boundary("singing_end", end, self.output_file, {
            "start_ms": round(start * 1000),
            "start_formatted": format_timestamp(start),
            "singing_prob": prob,
        })
        logger.info("[SINGING] Singing ended at %s (started %s, p=%.2f)",
                    format_timestamp(end), format_timestamp(start), prob)

    def log_summary(self) -> None:
        """Log every singing range found; call after ``finish``."""
        if not self.ranges:
            logger.info("[SINGING] No possible singing found (threshold %.2f, hold %.2f)",
                        self.threshold, self.hold_threshold)
            return
        logger.info("[SINGING] Possible singing (threshold %.2f, hold %.2f):", self.threshold, self.hold_threshold)
        for start, end, prob in self.ranges:
            logger.info("[SINGING]   %s -> %s (%.1fs, p=%.2f)",
                        format_timestamp(start), format_timestamp(end), end - start, prob)


def transcribe_vad_segment(
    segment: AudioSegment,
    index: int,
    transcriber: AudioTranscriber,
    output_file: IO[str],
    clip_repetitions: bool = False,
    singing: SingingTracker | None = None,
) -> None:
    """Transcribe one VAD segment and write its boundary, singing and transcript records."""
    assert segment.duration_seconds is not None
    start_fmt = format_timestamp(segment.start)
    logger.info("[VAD] Segment %d: %s (%.2fs), duration=%.2fs", index, start_fmt, segment.start, segment.duration_seconds)

    timeline = singing.score(segment) if singing is not None else None
    write_jsonl_boundary("segment_start", segment.start, output_file)
    if singing is not None and timeline is not None:
        singing.write_events(timeline, segment.audio)

    transcribed = transcriber.transcribe(segment.audio, segment.start)
    for ts in transcribed:
        write_jsonl_segment(ts, output_file, clip_repetitions=clip_repetitions, singing=timeline)

    write_jsonl_boundary("segment_end", segment.start + segment.duration_seconds, output_file)


def stream_transcribe_with_vad(
    audio_file: str,
    transcriber: AudioTranscriber,
    output_file: IO[str],
    min_speech_seconds: float = DEFAULT_MIN_SPEECH_SECONDS,
    soft_limit_seconds: float | None = DEFAULT_SOFT_LIMIT_SECONDS,
    speech_threshold: float = DEFAULT_SPEECH_THRESHOLD,
    min_silence_duration_ms: int = DEFAULT_MIN_SILENCE_DURATION_MS,
    look_back_seconds: float = DEFAULT_LOOK_BACK_SECONDS,
    hard_limit_seconds: float | None = None,
    clip_repetitions: bool = False,
    singing_detector: "SingingDetector | None" = None,
    singing_threshold: float = DEFAULT_SINGING_THRESHOLD,
    singing_hold_threshold: float = DEFAULT_SINGING_HOLD_THRESHOLD,
) -> int:
    """
    Stream audio through VAD and transcribe each segment immediately.

    Args:
        audio_file: Path to audio file
        transcriber: Pre-loaded AudioTranscriber instance
        output_file: File object to write JSONL output
        min_speech_seconds: Minimum speech duration in seconds
        soft_limit_seconds: Earliest cut point for a segment that reaches the hard limit
        speech_threshold: VAD speech detection threshold (0.0-1.0)
        min_silence_duration_ms: Minimum silence duration in ms to end segment
        look_back_seconds: Look-back buffer in seconds for segment start
        hard_limit_seconds: Hard limit on segment duration (from transcriber)
        clip_repetitions: Truncate heavily-repetitive transcript text
        singing_detector: When set, find where singing starts and ends in each VAD segment
        singing_threshold: Singing probability at which a singing range starts
        singing_hold_threshold: Singing probability a range needs to stay open

    Returns:
        Number of segments transcribed
    """
    write_jsonl_marker("stream_start", output_file)
    segment_count = 0

    singing = (SingingTracker(singing_detector, output_file, singing_threshold, singing_hold_threshold)
               if singing_detector else None)

    def on_segment_complete(segment: AudioSegment) -> None:
        nonlocal segment_count
        transcribe_vad_segment(
            segment, segment_count, transcriber, output_file,
            clip_repetitions=clip_repetitions,
            singing=singing,
        )
        segment_count += 1

    speech_detector = SpeechDetector(
        sample_rate=TARGET_SAMPLE_RATE,
        on_segment_complete=on_segment_complete,
        min_speech_seconds=min_speech_seconds,
        soft_limit_seconds=soft_limit_seconds,
        speech_threshold=speech_threshold,
        min_silence_duration_ms=min_silence_duration_ms,
        look_back_seconds=look_back_seconds,
        hard_limit_seconds=hard_limit_seconds if hard_limit_seconds is not None else DEFAULT_HARD_LIMIT_SECONDS,
    )

    window_size = get_window_size_samples()
    buffer: list[float] = []
    current_ts = 0.0
    chunks_read = 0

    for audio in ffmpeg_stream_float32(audio_file, target_sample_rate=TARGET_SAMPLE_RATE, ac=1):
        chunks_read += 1
        buffer.extend(audio)

        while len(buffer) >= window_size:
            window = np.array(buffer[:window_size], dtype=np.float32)
            if singing is not None:
                singing.feed(window, current_ts)
            speech_detector.process_window(window, current_ts)
            buffer = buffer[window_size:]
            current_ts += window_size / TARGET_SAMPLE_RATE

        if chunks_read % 1000 == 0:
            logger.info("Progress: %d chunks, %.2fs", chunks_read, current_ts)

    logger.info("End of stream: %d chunks, %.2fs", chunks_read, current_ts)
    speech_detector.flush()
    if singing is not None:
        singing.finish()
    write_jsonl_marker("stream_end", output_file)
    logger.info("Found %d speech segments", segment_count)
    if singing is not None:
        singing.log_summary()
    return segment_count


class _StopReading(Exception):
    """Raised by the first Ctrl-C while ``transcribe --stdin`` waits for input."""


def stream_transcribe_stdin_with_vad(
    transcriber: AudioTranscriber,
    min_speech_seconds: float = DEFAULT_MIN_SPEECH_SECONDS,
    soft_limit_seconds: float | None = DEFAULT_SOFT_LIMIT_SECONDS,
    speech_threshold: float = DEFAULT_SPEECH_THRESHOLD,
    min_silence_duration_ms: int = DEFAULT_MIN_SILENCE_DURATION_MS,
    look_back_seconds: float = DEFAULT_LOOK_BACK_SECONDS,
    hard_limit_seconds: float | None = None,
    clip_repetitions: bool = False,
    singing_detector: "SingingDetector | None" = None,
    singing_threshold: float = DEFAULT_SINGING_THRESHOLD,
    singing_hold_threshold: float = DEFAULT_SINGING_HOLD_THRESHOLD,
) -> int:
    """
    Stream WAV audio from stdin through VAD and transcribe each segment immediately.
    Output is always JSONL to stdout.

    Args:
        transcriber: Pre-loaded AudioTranscriber instance
        min_speech_seconds: Minimum speech duration in seconds
        soft_limit_seconds: Earliest cut point for a segment that reaches the hard limit
        speech_threshold: VAD speech detection threshold (0.0-1.0)
        min_silence_duration_ms: Minimum silence duration in ms to end segment
        look_back_seconds: Look-back buffer in seconds for segment start
        hard_limit_seconds: Hard limit on segment duration (from transcriber)
        clip_repetitions: Truncate heavily-repetitive transcript text
        singing_detector: When set, find where singing starts and ends in each VAD segment
        singing_threshold: Singing probability at which a singing range starts
        singing_hold_threshold: Singing probability a range needs to stay open

    Returns:
        Number of segments transcribed
    """
    segment_count = 0
    output_file = sys.stdout
    write_jsonl_marker("stream_start", output_file)

    singing = (SingingTracker(singing_detector, output_file, singing_threshold, singing_hold_threshold)
               if singing_detector else None)

    def on_segment_complete(segment: AudioSegment) -> None:
        nonlocal segment_count
        transcribe_vad_segment(
            segment, segment_count, transcriber, output_file,
            clip_repetitions=clip_repetitions,
            singing=singing,
        )
        segment_count += 1

    speech_detector = SpeechDetector(
        sample_rate=TARGET_SAMPLE_RATE,
        on_segment_complete=on_segment_complete,
        min_speech_seconds=min_speech_seconds,
        soft_limit_seconds=soft_limit_seconds,
        speech_threshold=speech_threshold,
        min_silence_duration_ms=min_silence_duration_ms,
        look_back_seconds=look_back_seconds,
        hard_limit_seconds=hard_limit_seconds if hard_limit_seconds is not None else DEFAULT_HARD_LIMIT_SECONDS,
    )

    window_size = get_window_size_samples()
    buffer: list[float] = []
    current_ts = 0.0
    chunks_read = 0

    # The first Ctrl-C ends the input like EOF: reading stops and the speech
    # already buffered (up to a whole segment, which on continuous audio such as
    # live radio only closes at the soft or hard limit) is still transcribed;
    # the run then ends with KeyboardInterrupt and no stream_end. The handler
    # only raises while blocked reading stdin, never mid-window or
    # mid-transcription. Later SIGINTs are ignored until the run ends: in a
    # pipeline such as `ffmpeg ... | uv run vad-transcribe-py ...`, uv re-sends
    # the terminal's SIGINT to this process, and that copy cannot be told apart
    # from a second Ctrl-C. What is left is bounded (no more input is read);
    # Ctrl-\ still aborts it.
    stop_requested = False
    reading = False

    def on_sigint(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True
        os_signal.signal(os_signal.SIGINT, os_signal.SIG_IGN)
        if reading:
            raise _StopReading

    handle_sigint = (
        threading.current_thread() is threading.main_thread()
        and os_signal.getsignal(os_signal.SIGINT) is os_signal.default_int_handler
    )
    if handle_sigint:
        os_signal.signal(os_signal.SIGINT, on_sigint)
    try:
        chunks = stream_stdin_wav()
        try:
            while not stop_requested:
                reading = True
                try:
                    audio = next(chunks, None)
                except _StopReading:
                    break
                finally:
                    reading = False
                if audio is None:
                    break
                chunks_read += 1
                buffer.extend(audio)

                while len(buffer) >= window_size:
                    window = np.array(buffer[:window_size], dtype=np.float32)
                    if singing is not None:
                        singing.feed(window, current_ts)
                    speech_detector.process_window(window, current_ts)
                    buffer = buffer[window_size:]
                    current_ts += window_size / TARGET_SAMPLE_RATE

                if chunks_read % 1000 == 0:
                    logger.info("Progress: %d chunks, %.2fs", chunks_read, current_ts)
        finally:
            chunks.close()

        if stop_requested:
            logger.info("Interrupted at %.2fs; transcribing the audio received so far "
                        "(Ctrl-\\ to abort)", current_ts)
        else:
            logger.info("End of stream: %d chunks, %.2fs", chunks_read, current_ts)
        speech_detector.flush()
        if singing is not None:
            singing.finish()
        if not stop_requested:
            write_jsonl_marker("stream_end", output_file)
        logger.info("Found %d speech segments", segment_count)
        if singing is not None:
            singing.log_summary()
    finally:
        if handle_sigint:
            os_signal.signal(os_signal.SIGINT, os_signal.default_int_handler)
    if stop_requested:
        raise KeyboardInterrupt
    return segment_count



def split_by_vad(
    audio_source: str,
    preserve_sample_rate: bool = False,
    output_format: str = "opus",
    min_speech_seconds: float = DEFAULT_MIN_SPEECH_SECONDS,
    soft_limit_seconds: float = DEFAULT_SOFT_LIMIT_SECONDS,
    hard_limit_seconds: float = DEFAULT_HARD_LIMIT_SECONDS,
    speech_threshold: float = DEFAULT_SPEECH_THRESHOLD,
    min_silence_duration_ms: int = DEFAULT_MIN_SILENCE_DURATION_MS,
    look_back_seconds: float = DEFAULT_LOOK_BACK_SECONDS,
) -> int:
    """
    Stream audio through VAD and save each segment to file.

    Args:
        audio_source: Path to audio file or URL
        preserve_sample_rate: If True, preserve original sample rate (mono).
                              If False (default), downsample to 16kHz mono.
        output_format: Output format - "opus" (16kbps) or "wav" (default: opus)
        min_speech_seconds: Minimum speech duration in seconds
        soft_limit_seconds: Earliest cut point for a segment that reaches the hard limit
        hard_limit_seconds: Maximum speech segment duration in seconds
        speech_threshold: VAD speech detection threshold (0.0-1.0)
        min_silence_duration_ms: Minimum silence duration in ms to end segment
        look_back_seconds: Look-back buffer in seconds for segment start

    Returns:
        Number of segments saved
    """
    # Create output directory: tmp/(filename without extension)/
    base_name = os.path.splitext(os.path.basename(audio_source))[0]
    output_dir = os.path.join("tmp", base_name)

    segment_count = 0

    if preserve_sample_rate:
        # Get original sample rate for preservation mode
        props = get_audio_properties(audio_source)
        orig_sr = props["sample_rate"]
        logger.info("Audio properties: %dHz (preserving sample rate)", orig_sr)

        # Rolling buffer for original audio (float32 mono)
        original_buffer: list[float] = []
        buffer_start_time = 0.0

        def on_segment_complete(segment: AudioSegment) -> None:
            nonlocal segment_count, original_buffer, buffer_start_time
            assert segment.duration_seconds is not None

            # Calculate sample range in original buffer (mono)
            seg_start_in_buffer = segment.start - buffer_start_time
            start_sample = int(seg_start_in_buffer * orig_sr)
            end_sample = int((seg_start_in_buffer + segment.duration_seconds) * orig_sr)

            # Clamp to buffer bounds
            start_sample = max(0, start_sample)
            end_sample = min(len(original_buffer), end_sample)

            # Extract original audio for this segment
            original_audio = np.array(original_buffer[start_sample:end_sample], dtype=np.float32)

            # Save with original sample rate (mono)
            path = save_audio_segment(
                segment, output_dir, segment_count,
                original_audio=original_audio,
                sample_rate=orig_sr,
                channels=1,
                output_format=output_format,
            )
            logger.info("[VAD] Saved: %s (duration=%.2fs)", path, segment.duration_seconds)

            # Trim buffer - keep only look-back audio for next segment
            look_back_samples = int(look_back_seconds * orig_sr)
            trim_to = max(0, end_sample - look_back_samples)
            if trim_to > 0:
                original_buffer = original_buffer[trim_to:]
                buffer_start_time += trim_to / orig_sr

            segment_count += 1

        speech_detector = SpeechDetector(
            sample_rate=TARGET_SAMPLE_RATE,
            on_segment_complete=on_segment_complete,
            min_speech_seconds=min_speech_seconds,
            soft_limit_seconds=soft_limit_seconds,
            hard_limit_seconds=hard_limit_seconds,
            speech_threshold=speech_threshold,
            min_silence_duration_ms=min_silence_duration_ms,
            look_back_seconds=look_back_seconds,
        )

        window_size = get_window_size_samples()
        vad_buffer: list[float] = []
        current_ts = 0.0
        chunks_read = 0

        # Stream at original sample rate, convert to mono
        for audio in ffmpeg_stream_float32(audio_source, ac=1):
            chunks_read += 1

            # Store original audio (float32) for later extraction
            original_buffer.extend(audio.tolist())

            # Resample to 16kHz for VAD
            resampled = resample_to_16k(audio, orig_sr)
            vad_buffer.extend(resampled.tolist())

            # Process VAD windows
            while len(vad_buffer) >= window_size:
                window = np.array(vad_buffer[:window_size], dtype=np.float32)
                speech_detector.process_window(window, current_ts)
                vad_buffer = vad_buffer[window_size:]
                current_ts += window_size / TARGET_SAMPLE_RATE

            if chunks_read % 1000 == 0:
                logger.info("Progress: %.2fs", current_ts)

        logger.info("End of stream: %d chunks, %.2fs", chunks_read, current_ts)
        speech_detector.flush()

    else:
        # Default mode: downsample to 16kHz mono (simpler, less memory)
        def on_segment_complete_default(segment: AudioSegment) -> None:
            nonlocal segment_count
            path = save_audio_segment(segment, output_dir, segment_count, output_format=output_format)
            logger.info("[VAD] Saved: %s (duration=%.2fs)", path, segment.duration_seconds)
            segment_count += 1

        speech_detector = SpeechDetector(
            sample_rate=TARGET_SAMPLE_RATE,
            on_segment_complete=on_segment_complete_default,
            min_speech_seconds=min_speech_seconds,
            soft_limit_seconds=soft_limit_seconds,
            hard_limit_seconds=hard_limit_seconds,
            speech_threshold=speech_threshold,
            min_silence_duration_ms=min_silence_duration_ms,
            look_back_seconds=look_back_seconds,
        )

        window_size = get_window_size_samples()
        buffer: list[float] = []
        current_ts = 0.0
        chunks_read = 0

        # Stream at 16kHz mono
        for audio in ffmpeg_stream_float32(audio_source, target_sample_rate=TARGET_SAMPLE_RATE, ac=1):
            chunks_read += 1
            buffer.extend(audio)

            while len(buffer) >= window_size:
                window = np.array(buffer[:window_size], dtype=np.float32)
                speech_detector.process_window(window, current_ts)
                buffer = buffer[window_size:]
                current_ts += window_size / TARGET_SAMPLE_RATE

            if chunks_read % 1000 == 0:
                logger.info("Progress: %.2fs", current_ts)

        logger.info("End of stream: %d chunks, %.2fs", chunks_read, current_ts)
        speech_detector.flush()

    return segment_count


def main():
    """Main entry point for the CLI."""
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stderr)
    load_dotenv()
    parser = argparse.ArgumentParser(
        description='Whisper transcription tool with streaming audio processing'
    )

    # Create subparsers for each action
    subparsers = parser.add_subparsers(dest='action', required=True, help='Action to perform')

    # TRANSCRIBE subcommand
    parser_transcribe = subparsers.add_parser('transcribe', help='Transcribe audio from a file or stdin')
    transcribe_input = parser_transcribe.add_mutually_exclusive_group(required=True)
    transcribe_input.add_argument('--file', type=str, help='Path to audio file')
    transcribe_input.add_argument('--stdin', action='store_true', help='Read WAV audio from stdin (always uses VAD, outputs to stdout)')
    parser_transcribe.add_argument('--output', type=str, default=None,
                                   help='Output path for JSONL transcript (default: stdout)')
    parser_transcribe.add_argument('--language', type=str, default=None,
                                   help='Language code for transcription '
                                        '(required for moonshine, optional for others). '
                                        'cohere-transcribe has no Cantonese and rejects yue.')
    parser_transcribe.add_argument('--model', type=str, default=None,
                                   help='Model name (default: large-v3-turbo for whisper, '
                                        'zai-org/GLM-ASR-Nano-2512 for glm-asr, '
                                        'mlx-community/Qwen3-ASR-0.6B-bf16 for qwen-asr-mlx, '
                                        'mlx-community/GLM-ASR-Nano-2512-8bit for glm-asr-mlx, '
                                        'nvidia/nemotron-3.5-asr-streaming-0.6b for nemotron-asr, '
                                        'CohereLabs/cohere-transcribe-2.0 for cohere-transcribe, '
                                        'auto-selected for moonshine, '
                                        'ignored for nvidia-whisper). '
                                        'Local directory paths are accepted by whisper, qwen-asr-rs, glm-asr, nemotron-asr, '
                                        'and cohere-transcribe. '
                                        'GGUF files are accepted only by qwen-asr-rs.')
    parser_transcribe.add_argument('--backend', type=str,
                                   choices=TRANSCRIBE_BACKENDS,
                                   default='whisper',
                                   help='Transcription backend (default: whisper). '
                                        'nvidia-whisper hits the hosted whisper-large-v3 endpoint at '
                                        'build.nvidia.com and requires NVIDIA_API_KEY in .env.')
    parser_transcribe.add_argument('--chinese-conversion', type=str,
                                   choices=['none', 'simplified', 'traditional'],
                                   default='none',
                                   help='Chinese character conversion for zh/yue languages: '
                                        'none (default), simplified (zh-Hans), traditional (zh-Hant)')
    parser_transcribe.add_argument('--threads', type=int, default=None,
                                   help='Number of CPU threads for inference '
                                        '(default: min(2, cpu_count) for moonshine, '
                                        'none for other backends)')
    parser_transcribe.add_argument('--no-condition', action='store_true',
                                   help='Disable conditioning on previous segment output '
                                        '(whisper, qwen-asr-rs, and qwen-asr-mlx backends). '
                                        'By default, each segment is conditioned on the prior transcript '
                                        'for consistency.')
    parser_transcribe.add_argument('--no-sub-timestamps', action='store_true',
                                   help='Disable sub-sentence timestamp splitting '
                                        '(whisper, nemotron-asr, and cohere-transcribe backends). Returns one segment per '
                                        'VAD segment instead of multiple timestamped chunks.')
    parser_transcribe.add_argument('--transcript-mode', type=str, choices=['verbatim', 'clean'], default=None,
                                   help='Transcript style for the cohere-transcribe backend: verbatim (default) '
                                        'keeps fillers and repeated words, clean leaves them out.')
    parser_transcribe.add_argument('--device', type=str, default=None,
                                   help='Device for whisper, qwen-asr-rs, glm-asr, nemotron-asr, and cohere-transcribe backends: '
                                        'cpu, metal/mps, or cuda '
                                        '(default: auto-detect cuda > mps > cpu). '
                                        'The qwen-asr-mlx and glm-asr-mlx backends always use Metal and ignore this flag. '
                                        'The nvidia-whisper backend runs server-side and ignores this flag.')
    parser_transcribe.add_argument('--speech-threshold', type=speech_threshold_arg,
                                   default=DEFAULT_SPEECH_THRESHOLD,
                                   help='VAD speech detection threshold 0.0-1.0 '
                                        f'(default: {DEFAULT_SPEECH_THRESHOLD}). Lower it (e.g. 0.1) '
                                        'for quiet or far-field recordings where VAD finds no speech.')
    parser_transcribe.add_argument('--single-instance', action='store_true',
                                   help='Prevent multiple instances from running simultaneously')
    parser_transcribe.add_argument('--clip-repetitions', action='store_true',
                                   help='Truncate heavily-repetitive transcript text. '
                                        'When a char-level pattern repeats ≥10 times in a row '
                                        '(e.g. "dungu dungu dungu …" or "好好好…"), the looped '
                                        'tail is replaced with "(indistinguishable speech)" '
                                        'after the first copy of the pattern. '
                                        'Lines under 100 chars are passed through unchanged. '
                                        'Off by default.')
    parser_transcribe.add_argument('--flag-singing', action='store_true',
                                   help='Score each VAD segment with the AudioSet AST classifier '
                                        f'({DEFAULT_SINGING_MODEL}) and write where singing starts '
                                        'and ends (singing_start / singing_end records) plus a per-line '
                                        'singing_prob and possible_singing to the JSONL, and to stderr. '
                                        'Off by default.')
    parser_transcribe.add_argument('--singing-threshold', type=speech_threshold_arg, default=DEFAULT_SINGING_THRESHOLD,
                                   help='Singing probability 0.0-1.0 at which --flag-singing starts a singing range '
                                        f'(default: {DEFAULT_SINGING_THRESHOLD})')
    parser_transcribe.add_argument('--singing-hold-threshold', type=speech_threshold_arg,
                                   default=DEFAULT_SINGING_HOLD_THRESHOLD,
                                   help='Singing probability 0.0-1.0 a singing range needs to stay open; '
                                        'at most --singing-threshold '
                                        f'(default: {DEFAULT_SINGING_HOLD_THRESHOLD})')

    # SPLIT subcommand
    parser_split = subparsers.add_parser('split', help='Split audio by VAD into Opus segments')
    split_input = parser_split.add_mutually_exclusive_group(required=True)
    split_input.add_argument('--file', type=str, help='Path to audio file')
    split_input.add_argument('--url', type=str, help='URL to audio (live streams not supported)')
    parser_split.add_argument('--preserve-sample-rate', action='store_true',
                              help='Preserve original sample rate (default: downsample to 16kHz)')
    parser_split.add_argument('--format', type=str, choices=['opus', 'wav'], default='opus',
                              help='Output format: opus (16kbps, default) or wav')
    parser_split.add_argument('--single-instance', action='store_true',
                              help='Prevent multiple instances from running simultaneously')
    add_vad_arguments(parser_split)

    args = parser.parse_args()

    try:
        lock = acquire_lock(args.action) if args.single_instance else None
        try:
            if lock:
                lock.acquire()

            if args.action == 'transcribe':
                if args.model in TRANSCRIBE_BACKENDS:
                    parser.error(
                        f"--model {args.model} is a backend name, not a model; "
                        f"use --backend {args.model} instead"
                    )
                if args.device is not None and args.backend == 'moonshine':
                    parser.error('--device is not supported by the moonshine backend')
                if args.transcript_mode is not None and args.backend != 'cohere-transcribe':
                    parser.error('--transcript-mode is only supported by the cohere-transcribe backend')
                if args.singing_hold_threshold > args.singing_threshold:
                    parser.error(f'--singing-hold-threshold {args.singing_hold_threshold} is above '
                                 f'--singing-threshold {args.singing_threshold}')

                if args.threads is not None:
                    num_threads = args.threads
                elif args.backend == 'moonshine':
                    num_threads = min(2, os.cpu_count() or 1)
                else:
                    num_threads = None
                if num_threads is not None:
                    logger.info("Using %d thread(s)", num_threads)

                singing_detector = None
                if args.flag_singing:
                    from vad_transcribe_py.singing_detector import SingingDetector
                    singing_detector = SingingDetector(device=args.device)

                # Handle stdin mode separately (no validation, always VAD, always stdout)
                if getattr(args, 'stdin', False):
                    transcriber = create_transcriber(
                        args.language, args.model, args.backend,
                        args.chinese_conversion,
                        num_threads=num_threads,
                        condition=False if args.no_condition else None,
                        sub_timestamps=not args.no_sub_timestamps,
                        device=args.device,
                        transcript_mode=args.transcript_mode,
                    )
                    try:
                        segment_count = stream_transcribe_stdin_with_vad(
                            transcriber,
                            hard_limit_seconds=transcriber.hard_limit_seconds,
                            soft_limit_seconds=transcriber.soft_limit_seconds,
                            min_silence_duration_ms=transcriber.min_silence_duration_ms,
                            speech_threshold=args.speech_threshold,
                            clip_repetitions=args.clip_repetitions,
                            singing_detector=singing_detector,
                            singing_threshold=args.singing_threshold,
                            singing_hold_threshold=args.singing_hold_threshold,
                        )
                    except KeyboardInterrupt:
                        logger.info("Stopped by Ctrl-C")
                        sys.exit(130)
                    logger.info("Transcribed %d segments from stdin", segment_count)
                else:
                    # File mode
                    audio_source = args.file
                    validate_audio_source(audio_source)

                    transcriber = create_transcriber(
                        args.language, args.model, args.backend,
                        args.chinese_conversion,
                        num_threads=num_threads,
                        condition=False if args.no_condition else None,
                        sub_timestamps=not args.no_sub_timestamps,
                        device=args.device,
                        transcript_mode=args.transcript_mode,
                    )

                    # Determine output destination
                    if args.output:
                        directory = os.path.dirname(args.output)
                        if directory:
                            os.makedirs(directory, exist_ok=True)
                        output_file = open(args.output, "w", encoding="utf-8")
                    else:
                        output_file = sys.stdout

                    try:
                        segment_count = stream_transcribe_with_vad(
                            audio_source, transcriber, output_file,
                            hard_limit_seconds=transcriber.hard_limit_seconds,
                            soft_limit_seconds=transcriber.soft_limit_seconds,
                            min_silence_duration_ms=transcriber.min_silence_duration_ms,
                            speech_threshold=args.speech_threshold,
                            clip_repetitions=args.clip_repetitions,
                            singing_detector=singing_detector,
                            singing_threshold=args.singing_threshold,
                            singing_hold_threshold=args.singing_hold_threshold,
                        )

                        if args.output:
                            logger.info("Transcript written to %s (%d segments)", args.output, segment_count)
                    finally:
                        if args.output:
                            output_file.close()

            elif args.action == 'split':
                audio_source = args.file if args.file else args.url
                validate_audio_source(audio_source)
                segment_count = split_by_vad(
                    audio_source, args.preserve_sample_rate, args.format,
                    min_speech_seconds=args.min_speech_seconds,
                    soft_limit_seconds=args.soft_limit_seconds,
                    hard_limit_seconds=args.hard_limit_seconds,
                    speech_threshold=args.speech_threshold,
                    min_silence_duration_ms=args.min_silence_duration_ms,
                    look_back_seconds=args.look_back_seconds,
                )
                base_name = os.path.splitext(os.path.basename(audio_source))[0]
                output_dir = os.path.join("tmp", base_name)
                logger.info("Saved %d segments to %s", segment_count, output_dir)
        finally:
            if lock:
                lock.release()

    except LockError as e:
        logger.error("%s", e)
        sys.exit(1)
    except (ValueError, RuntimeError) as e:
        logger.error("Error: %s", e)
        sys.exit(1)


if __name__ == '__main__':
    main()
