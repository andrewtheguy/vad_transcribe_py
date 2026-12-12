"""Transcribe an audio file and highlight the transcript lines flagged as singing.

Usage (normally through scripts/test_singing.sh):

    uv run python scripts/test_singing.py AUDIO_FILE

Uses fixed settings: qwen-asr-mlx, Cantonese (yue), traditional Chinese, and
the default singing threshold. Prints only transcript lines as they finish,
singing ones marked with a note symbol (bold magenta on a terminal), then the
merged singing ranges. Model-loading and VAD logs are hidden. The JSONL
transcript is written as it goes to ``<audio name>.singing.jsonl.partial`` in
the current directory, then moved to ``<audio name>.singing.jsonl``
(``.singing-2.jsonl`` and so on if that exists, so nothing is overwritten)
once transcription finishes. If the run is interrupted or fails, the
``.partial`` file stays in the current directory with everything written so far.
"""

import itertools
import json
import os
import sys
import warnings

# Hide progress bars and library chatter before the libraries are imported.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")
warnings.filterwarnings("ignore")

import logging  # noqa: E402

logging.disable(logging.WARNING)

from vad_transcribe_py.audio_transcriber import create_transcriber  # noqa: E402
from vad_transcribe_py.cli import (  # noqa: E402
    format_timestamp,
    singing_ranges,
    stream_transcribe_with_vad,
    validate_audio_source,
)
from vad_transcribe_py.singing_detector import DEFAULT_SINGING_THRESHOLD, SingingDetector  # noqa: E402

BACKEND = "qwen-asr-mlx"
LANGUAGE = "yue"
CHINESE_CONVERSION = "traditional"


PARTIAL_SUFFIX = ".partial"


def jsonl_names(audio: str):
    """Yield ``<audio name>.singing[-N].jsonl`` paths in the current directory."""
    stem = os.path.splitext(os.path.basename(audio))[0]
    n = 1
    while True:
        yield os.path.abspath(f"{stem}.singing.jsonl" if n == 1 else f"{stem}.singing-{n}.jsonl")
        n += 1


def open_partial_jsonl(audio: str):
    """Create ``<audio name>.singing[-N].jsonl.partial`` in the current directory.

    Skips any N whose final or partial file already exists, so nothing is overwritten.
    """
    for name in jsonl_names(audio):
        if os.path.exists(name):
            continue
        try:
            return open(name + PARTIAL_SUFFIX, "x", encoding="utf-8")
        except FileExistsError:
            continue
    raise AssertionError("unreachable")


def finalize_jsonl(partial: str, audio: str) -> str:
    """Move the finished partial file to its final name, never overwriting; return that name."""
    preferred = partial.removesuffix(PARTIAL_SUFFIX)
    for name in itertools.chain([preferred], jsonl_names(audio)):
        try:
            os.link(partial, name)  # unlike rename, fails instead of overwriting
        except FileExistsError:
            continue
        os.unlink(partial)
        return name
    raise AssertionError("unreachable")


class TranscriptPrinter:
    """File-like sink for transcribe's JSONL.

    Saves every JSONL line to ``jsonl_file`` and prints each transcript line as
    it arrives.
    """

    def __init__(self, color: bool, jsonl_file):
        self.jsonl_file = jsonl_file
        self.on = "\033[1;35m" if color else ""
        self.off = "\033[0m" if color else ""
        self.flags: list[tuple[float, float, bool]] = []
        self._segment_start = 0.0
        self._segment_singing = False

    def mark(self, text: str) -> str:
        return f"{self.on}♪ {text}{self.off}"

    def write(self, data: str) -> int:
        self.jsonl_file.write(data)
        for line in data.splitlines():
            if line.strip():
                self._handle(json.loads(line))
        return len(data)

    def flush(self) -> None:
        self.jsonl_file.flush()
        sys.stdout.flush()

    def _handle(self, record: dict) -> None:
        kind = record["type"]
        if kind == "segment_start":
            self._segment_start = record["timestamp_ms"] / 1000
            self._segment_singing = bool(record["possible_singing"])
        elif kind == "segment_end":
            self.flags.append((self._segment_start, record["timestamp_ms"] / 1000, self._segment_singing))
        elif kind == "transcript":
            singing = bool(record["possible_singing"])
            line = f"[{record['start_formatted']} -> {record['end_formatted']}] {record['text']}"
            print(self.mark(line) if singing else f"  {line}", flush=True)


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print("usage: scripts/test_singing.sh AUDIO_FILE", file=sys.stderr)
        sys.exit(2)
    audio = sys.argv[1]
    if not os.path.isfile(audio):
        print(f"error: audio file not found: {audio}", file=sys.stderr)
        sys.exit(1)
    validate_audio_source(audio)

    color = sys.stdout.isatty() and "NO_COLOR" not in os.environ

    print("Loading models...", file=sys.stderr, flush=True)
    detector = SingingDetector()
    transcriber = create_transcriber(LANGUAGE, None, BACKEND, CHINESE_CONVERSION)

    jsonl_file = open_partial_jsonl(audio)
    partial = jsonl_file.name
    try:
        with jsonl_file:
            print(f"Writing JSONL to {partial} (renamed when done)", file=sys.stderr)
            print(f"Transcribing {os.path.basename(audio)} (singing lines marked with ♪)\n",
                  file=sys.stderr, flush=True)
            printer = TranscriptPrinter(color, jsonl_file)
            stream_transcribe_with_vad(
                audio, transcriber, printer,  # type: ignore[arg-type]
                hard_limit_seconds=transcriber.hard_limit_seconds,
                soft_limit_seconds=transcriber.soft_limit_seconds,
                min_silence_duration_ms=transcriber.min_silence_duration_ms,
                singing_detector=detector,
                singing_threshold=DEFAULT_SINGING_THRESHOLD,
            )
    except BaseException:
        print(f"\nStopped early; partial JSONL kept at {partial}", file=sys.stderr, flush=True)
        raise
    final = finalize_jsonl(partial, audio)

    ranges = singing_ranges(printer.flags)
    print()
    if not ranges:
        print(f"No possible singing found (threshold {DEFAULT_SINGING_THRESHOLD}).")
    else:
        print(f"Possible singing (threshold {DEFAULT_SINGING_THRESHOLD}):")
        for start, end, count in ranges:
            print(printer.mark(f"{format_timestamp(start)} -> {format_timestamp(end)} "
                               f"({count} segment{'s' if count != 1 else ''})"))
    print(f"\nJSONL saved to {final}")


if __name__ == "__main__":
    main()
