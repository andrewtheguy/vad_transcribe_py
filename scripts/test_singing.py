"""Transcribe any source ffmpeg can read and show where singing starts and ends.

Usage (works from any directory):

    uv run --project /path/to/vad_transcribe_py \\
      python /path/to/vad_transcribe_py/scripts/test_singing.py SOURCE \\
      [--language en] [--backend qwen-asr-mlx] [--model NAME] \\
      [--chinese-conversion traditional]

SOURCE is anything ffmpeg reads: a file, an http(s) URL, or a live stream such
as an HLS .m3u8 (stop it with Ctrl-C). Runs

    ffmpeg ... -f wav - | vad-transcribe-py transcribe --stdin --flag-singing ...

and reads its JSONL. Prints each transcript line as it arrives, singing ones
marked with a note symbol (bold magenta on a terminal), with a line where
singing starts and where it ends, then the singing ranges. ffmpeg and transcribe logs go to a temp file, shown only if one fails.

The JSONL is written as it arrives to ``<name>.singing.jsonl.partial`` in the
current directory, where ``<name>`` is the file name for a file, or
``<host>-<start time>`` for a URL. Only when the stream ends with its
``stream_end`` record and both ffmpeg and transcribe exited 0 is it moved to
``<name>.singing.jsonl`` (``.singing-2.jsonl`` and so on if that exists, so
nothing is overwritten); otherwise (Ctrl-C, a dropped live stream, a failure)
the ``.partial`` file stays with everything received. ``stream_end`` alone
cannot prove success: transcribe also writes it when ffmpeg fails partway,
since it only sees EOF.

Unlike a shell script, Python reads this whole file before running it, so
editing it while a run is in progress does not break that run.
"""

import argparse
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from collections import deque
from urllib.parse import urlparse

from vad_transcribe_py.cli import TRANSCRIBE_BACKENDS

PARTIAL_SUFFIX = ".partial"


def output_stem(source: str) -> str:
    """Name the JSONL after a file, or after a URL's host and the start time."""
    if "://" in source:
        host = (urlparse(source).hostname or "stream").split(".")[0]
        return f"{host}-{time.strftime('%Y%m%d-%H%M%S')}"
    return os.path.splitext(os.path.basename(source))[0]


def jsonl_names(stem: str):
    """Yield ``<stem>.singing[-N].jsonl`` paths in the current directory."""
    n = 1
    while True:
        yield os.path.abspath(f"{stem}.singing.jsonl" if n == 1 else f"{stem}.singing-{n}.jsonl")
        n += 1


def open_partial_jsonl(stem: str):
    """Create ``<stem>.singing[-N].jsonl.partial`` in the current directory.

    Skips any N whose final or partial file already exists, so nothing is overwritten.
    """
    for name in jsonl_names(stem):
        if os.path.exists(name):
            continue
        try:
            return open(name + PARTIAL_SUFFIX, "x", encoding="utf-8")
        except FileExistsError:
            continue
    raise AssertionError("unreachable")


def finalize_jsonl(partial: str, stem: str) -> str:
    """Move the finished partial file to its final name, never overwriting; return that name."""
    preferred = partial.removesuffix(PARTIAL_SUFFIX)
    for name in itertools.chain([preferred], jsonl_names(stem)):
        try:
            os.link(partial, name)  # unlike rename, fails instead of overwriting
        except FileExistsError:
            continue
        os.unlink(partial)
        return name
    raise AssertionError("unreachable")


class TranscriptPrinter:
    """Prints transcript lines and singing boundaries, and collects singing ranges."""

    def __init__(self, color: bool):
        self.on = "\033[1;35m" if color else ""
        self.off = "\033[0m" if color else ""
        self.ranges: list[tuple[str, str, float]] = []  # (start, end, prob) from singing_end
        self.open_start: str | None = None  # a singing_start not yet ended
        self.segments = 0  # VAD segments seen
        self.flagging = False  # whether any transcript carried a singing score
        self.ended = False  # saw stream_end
        # Lines of the segment being read, keyed for time order: a segment's
        # singing_start / singing_end records come before its transcripts.
        self._pending: list[tuple[tuple[int, int], str]] | None = None

    def mark(self, text: str) -> str:
        return f"{self.on}♪ {text}{self.off}"

    def _emit(self, key: tuple[int, int], text: str) -> None:
        """Print now, or hold until the end of the segment being read."""
        if self._pending is None:
            print(text, flush=True)
        else:
            self._pending.append((key, text))

    def _flush(self) -> None:
        """Print the held lines in time order (a marker before a line that starts with it)."""
        for _, text in sorted(self._pending or [], key=lambda item: item[0]):
            print(text, flush=True)
        self._pending = None

    def handle(self, record: dict) -> None:
        kind = record.get("type")
        if kind == "segment_start":
            self.segments += 1
            self._pending = []
        elif kind == "segment_end":
            self._flush()
        elif kind == "singing_start":
            self.flagging = True
            self.open_start = record["timestamp_formatted"]
            self._emit((record["timestamp_ms"], 0), self.mark(f"--- singing starts at {self.open_start} ---"))
        elif kind == "singing_end":
            self.flagging = True
            self.open_start = None
            self.ranges.append((record["start_formatted"], record["timestamp_formatted"], record["singing_prob"]))
            self._emit((record["timestamp_ms"], -1),
                       self.mark(f"--- singing ends at {record['timestamp_formatted']} ---"))
        elif kind == "transcript":
            self.flagging = self.flagging or record.get("singing_prob") is not None
            line = f"[{record['start_formatted']} -> {record['end_formatted']}] {record['text']}"
            self._emit((record["start_ms"], 1), self.mark(line) if record.get("possible_singing") else f"  {line}")
        elif kind == "stream_end":
            self.ended = True

    def print_ranges(self) -> None:
        self._flush()  # a segment cut off by an interrupted stream
        print()
        if not self.segments:
            print("No speech segments found.")
            return
        if not self.flagging:
            print("No singing scores in the input (run transcribe with --flag-singing).")
            return
        if not self.ranges and self.open_start is None:
            print("No possible singing found.")
            return
        print("Possible singing:")
        for start, end, prob in self.ranges:
            print(self.mark(f"{start} -> {end} (p={prob:.2f})"))
        if self.open_start is not None:
            print(self.mark(f"{self.open_start} -> (no end received)"))


def transcribe_command(args: argparse.Namespace) -> list[str]:
    """``vad-transcribe-py transcribe`` from this interpreter's environment."""
    cmd = [sys.executable, "-m", "vad_transcribe_py.cli", "transcribe",
           "--stdin", "--backend", args.backend, "--language", args.language,
           "--chinese-conversion", args.chinese_conversion, "--flag-singing"]
    if args.model is not None:
        cmd += ["--model", args.model]
    return cmd


def log_tail(path: str, lines: int = 20) -> str:
    with open(path, encoding="utf-8", errors="replace") as f:
        return "".join(deque(f, maxlen=lines))


def run(args: argparse.Namespace) -> int:
    """Run the pipeline, print and save its JSONL; return the exit status."""
    # Ctrl-C reaches ffmpeg and transcribe too (same process group). Record it
    # and keep reading so every line they still send is printed and saved.
    # A Python handler, unlike SIG_IGN, is not inherited by the children.
    interrupted = False

    def on_sigint(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, on_sigint)

    stem = output_stem(args.source)
    printer = TranscriptPrinter(sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    log_fd, log = tempfile.mkstemp(prefix="test_singing.", suffix=".log")
    model = args.model or "its default model"
    print(f"Loading {args.backend} ({model}) and transcribing {args.source} in {args.language} "
          "(singing lines marked with ♪)", file=sys.stderr, flush=True)

    with os.fdopen(log_fd, "wb") as log_file, open_partial_jsonl(stem) as jsonl_file:
        partial = jsonl_file.name
        print(f"Writing JSONL to {partial} (renamed when the stream ends)", file=sys.stderr, flush=True)
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", args.source,
             "-ac", "1", "-ar", "16000", "-f", "wav", "-"],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=log_file)
        transcribe = subprocess.Popen(
            transcribe_command(args),
            stdin=ffmpeg.stdout, stdout=subprocess.PIPE, stderr=log_file,
            env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        ffmpeg.stdout.close()  # only transcribe reads it now; lets ffmpeg see SIGPIPE

        for raw in transcribe.stdout:
            line = raw.decode("utf-8", errors="replace")
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                print(f"(not JSONL, skipped) {line.rstrip()}", file=sys.stderr)
                continue
            jsonl_file.write(line if line.endswith("\n") else line + "\n")
            jsonl_file.flush()
            printer.handle(record)
        transcribe.stdout.close()
        statuses = (ffmpeg.wait(), transcribe.wait())

    printer.print_ranges()
    sys.stdout.flush()  # keep the ranges ahead of any stderr log tail when piped
    if interrupted or any(s in (130, -signal.SIGINT) for s in statuses):
        os.unlink(log)
        print(f"\nInterrupted; partial JSONL kept at {partial}")
        return 130
    if any(statuses):
        print(f"ffmpeg/transcribe exited with status {statuses[0]}/{statuses[1]}; "
              f"last lines of their log ({log}):", file=sys.stderr)
        sys.stderr.write(log_tail(log))
        print(f"\nNot finalized; partial JSONL kept at {partial}")
        return 1
    os.unlink(log)
    if not printer.ended:
        print(f"\nStream stopped before its end; partial JSONL kept at {partial}")
        return 1
    print(f"\nJSONL saved to {finalize_jsonl(partial, stem)}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe SOURCE with --flag-singing and show where singing starts and ends.",
    )
    parser.add_argument("source", help="a file, URL or live stream ffmpeg can read")
    parser.add_argument("--language", default="en",
                        help="transcribe --language code, such as yue for Cantonese (default: en)")
    parser.add_argument("--backend", choices=TRANSCRIBE_BACKENDS, default="qwen-asr-mlx",
                        help="transcribe --backend (default: qwen-asr-mlx)")
    parser.add_argument("--model", default=None,
                        help="transcribe --model (default: the backend's default model)")
    parser.add_argument("--chinese-conversion", choices=["none", "simplified", "traditional"],
                        default="traditional",
                        help="transcribe --chinese-conversion (default: traditional)")
    sys.exit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
