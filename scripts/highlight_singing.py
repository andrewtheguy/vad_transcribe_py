"""Highlight likely singing in a `vad-transcribe-py transcribe` JSONL transcript.

Two modes:

* With ``--audio``: decode the source audio, score every VAD segment
  (``segment_start``/``segment_end`` pairs in the JSONL) with the AudioSet AST
  classifier, and print the transcript with singing segments highlighted.
* Without ``--audio``: read the ``singing_prob`` field that
  ``transcribe --flag-singing`` already wrote into each transcript record.

Examples:

    uv run python scripts/highlight_singing.py test.jsonl --audio episode.mp3
    uv run python scripts/highlight_singing.py test.jsonl --audio episode.mp3 --labels --threshold 0.4
    uv run python scripts/highlight_singing.py flagged.jsonl
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from vad_transcribe_py._utils import format_timestamp
from vad_transcribe_py.singing_detector import (
    DEFAULT_SINGING_MODEL,
    DEFAULT_SINGING_THRESHOLD,
    SAMPLE_RATE,
    SingingDetector,
    SingingScore,
)

RESET = "\033[0m"
BOLD_MAGENTA = "\033[1;35m"
YELLOW = "\033[33m"
DIM = "\033[2m"


@dataclass
class Segment:
    start: float
    end: float
    texts: list[str] = field(default_factory=list)
    stored_prob: float | None = None
    score: SingingScore | None = None

    @property
    def prob(self) -> float | None:
        return self.score.singing_prob if self.score is not None else self.stored_prob


def load_segments(path: str) -> tuple[list[Segment], bool]:
    """Group transcript records into VAD segments.

    Uses segment_start/segment_end boundaries when present; a transcript record
    outside any boundary pair becomes its own segment. Returns the segments and
    whether the file ends with a ``stream_end`` marker (a finished transcript).
    """
    segments: list[Segment] = []
    current: Segment | None = None
    complete = False
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{lineno}: invalid JSON: {e}")
            kind = record.get("type")
            if kind == "stream_end":
                complete = True
            elif kind == "segment_start":
                current = Segment(start=record["timestamp_ms"] / 1000, end=record["timestamp_ms"] / 1000)
                segments.append(current)
            elif kind == "segment_end":
                if current is not None:
                    current.end = record["timestamp_ms"] / 1000
                current = None
            elif kind == "transcript":
                target = current
                if target is None:
                    target = Segment(start=record["start_ms"] / 1000, end=record["end_ms"] / 1000)
                    segments.append(target)
                target.end = max(target.end, record["end_ms"] / 1000)
                if record.get("text"):
                    target.texts.append(record["text"])
                if record.get("singing_prob") is not None:
                    target.stored_prob = record["singing_prob"]
    # A segment_start with no transcript or segment_end after it: the run stopped mid-segment.
    if current is not None and not current.texts and current.end <= current.start:
        segments.remove(current)
    return segments, complete


def decode_audio(path: str) -> npt.NDArray[np.float32]:
    """Decode any ffmpeg-readable audio to 16 kHz mono float32."""
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path,
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
    )
    if result.returncode != 0:
        raise SystemExit(f"ffmpeg failed: {result.stderr.decode(errors='replace')}")
    return np.frombuffer(result.stdout, dtype=np.float32)


def merge_ranges(segments: list[Segment], threshold: float, max_gap: float) -> list[tuple[float, float, int]]:
    """Merge consecutive flagged segments separated by at most ``max_gap`` seconds."""
    ranges: list[tuple[float, float, int]] = []
    for seg in segments:
        if seg.prob is None or seg.prob < threshold:
            continue
        if ranges and seg.start - ranges[-1][1] <= max_gap:
            start, _, count = ranges[-1]
            ranges[-1] = (start, seg.end, count + 1)
        else:
            ranges.append((seg.start, seg.end, 1))
    return ranges


def main() -> None:
    parser = argparse.ArgumentParser(description="Highlight likely singing in a transcribe JSONL file.")
    parser.add_argument("jsonl", help="JSONL transcript written by `vad-transcribe-py transcribe`")
    parser.add_argument("--audio", help="Source audio the transcript came from. "
                                        "Omit to use singing_prob already stored in the JSONL.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_SINGING_THRESHOLD,
                        help=f"Singing probability that flags a segment (default: {DEFAULT_SINGING_THRESHOLD})")
    parser.add_argument("--model", default=DEFAULT_SINGING_MODEL, help=f"AST model (default: {DEFAULT_SINGING_MODEL})")
    parser.add_argument("--device", default=None, help="cpu, mps/metal, or cuda (default: auto)")
    parser.add_argument("--labels", action="store_true", help="Show the top AudioSet labels for each segment")
    parser.add_argument("--merge-gap", type=float, default=30.0,
                        help="Merge flagged segments this many seconds apart into one range in the summary (default: 30)")
    parser.add_argument("--no-color", action="store_true", help="Disable ANSI colors")
    args = parser.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stderr)
    color = not args.no_color and sys.stdout.isatty() and "NO_COLOR" not in os.environ

    def paint(text: str, code: str) -> str:
        return f"{code}{text}{RESET}" if color else text

    segments, complete = load_segments(args.jsonl)
    if not segments:
        raise SystemExit(f"No segments found in {args.jsonl}")
    if not complete:
        print(paint(f"Warning: {args.jsonl} has no stream_end marker; the transcript is incomplete "
                    f"(last segment ends at {format_timestamp(segments[-1].end)}).", YELLOW), file=sys.stderr)

    if args.audio:
        audio = decode_audio(args.audio)
        detector = SingingDetector(args.model, device=args.device)
        for i, seg in enumerate(segments, 1):
            print(f"\rScoring segment {i}/{len(segments)}", end="", file=sys.stderr, flush=True)
            clip = audio[int(seg.start * SAMPLE_RATE):int(seg.end * SAMPLE_RATE)]
            if len(clip) > 0:
                seg.score = detector.score(clip)
        print(file=sys.stderr)
    elif all(seg.stored_prob is None for seg in segments):
        raise SystemExit("JSONL has no singing_prob fields: pass --audio, or transcribe with --flag-singing")

    for seg in segments:
        prob = seg.prob
        flagged = prob is not None and prob >= args.threshold
        stamp = f"[{format_timestamp(seg.start)} -> {format_timestamp(seg.end)}]"
        text = " ".join(seg.texts) or "(no text)"
        if prob is None:
            tag = "   ?   "
        elif seg.score is not None:
            tag = f"{prob:.2f}/{seg.score.singing_prob_max:.2f}"
        else:
            tag = f"{prob:.2f}"
        if flagged:
            line = paint(f"♪ {tag} {stamp} {text}", BOLD_MAGENTA)
        elif prob is not None and prob >= args.threshold / 2:
            line = paint(f"  {tag} {stamp} {text}", YELLOW)
        else:
            line = f"  {paint(tag, DIM)} {stamp} {text}"
        print(line)
        if args.labels and seg.score is not None:
            s = seg.score
            labels = ", ".join(f"{name} {p:.2f}" for name, p in s.top_labels)
            print(paint(f"      music={s.music_prob:.2f} speech={s.speech_prob:.2f} "
                        f"singing-class={s.singing_class_prob:.2f} | {labels}", DIM))

    ranges = merge_ranges(segments, args.threshold, args.merge_gap)
    print()
    if not ranges:
        print(f"No segments at or above singing threshold {args.threshold}.")
        return
    print(f"Likely singing (threshold {args.threshold}, merged within {args.merge_gap:g}s):")
    for start, end, count in ranges:
        print(paint(f"  {format_timestamp(start)} -> {format_timestamp(end)}  ({count} segment{'s' if count != 1 else ''})",
                    BOLD_MAGENTA))


if __name__ == "__main__":
    main()
