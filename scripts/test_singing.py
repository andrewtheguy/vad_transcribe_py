"""Format ``vad-transcribe-py transcribe`` JSONL from stdin, highlighting singing.

Usage (normally through scripts/test_singing.sh, which builds the whole pipeline):

    ffmpeg -loglevel error -i SOURCE -ac 1 -ar 16000 -f wav - \\
      | uv run vad-transcribe-py transcribe --stdin --flag-singing ... \\
      | uv run python scripts/test_singing.py [SOURCE]

Prints each transcript line as it arrives, singing ones marked with a note
symbol (bold magenta on a terminal), then the merged singing ranges. SOURCE
only names the saved JSONL: ``<file name>.singing.jsonl`` for a file, or
``<host>-<start time>.singing.jsonl`` for a URL (``stdin-<start time>`` when
omitted).

The JSONL is written as it arrives to ``<name>.singing.jsonl.partial`` in the
current directory. Only when the stream ends with its ``stream_end`` record is
it moved to ``<name>.singing.jsonl`` (``.singing-2.jsonl`` and so on if that
exists, so nothing is overwritten); otherwise (Ctrl-C, a dropped live stream,
a crash upstream) the ``.partial`` file stays with everything received.
Ctrl-C is ignored here so the lines already sent are still read and saved.

``stream_end`` alone cannot prove success: transcribe also writes it when ffmpeg
fails partway, since it only sees EOF. So test_singing.sh passes
``--defer-finalize FILE``, which writes the ``.partial`` path to FILE instead of
renaming it, and runs ``--finalize PARTIAL`` only after every pipeline stage
exited successfully.
"""

import argparse
import itertools
import json
import os
import re
import signal
import sys
import time
from urllib.parse import urlparse

from vad_transcribe_py.cli import format_timestamp, singing_ranges

PARTIAL_SUFFIX = ".partial"


def output_stem(source: str | None) -> str:
    """Name the JSONL after a file, or after a URL's host (or stdin) and the start time."""
    started = time.strftime("%Y%m%d-%H%M%S")
    if source is None:
        return f"stdin-{started}"
    if "://" in source:
        host = (urlparse(source).hostname or "stream").split(".")[0]
        return f"{host}-{started}"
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
    """Prints transcript lines and collects per-segment singing flags."""

    def __init__(self, color: bool):
        self.on = "\033[1;35m" if color else ""
        self.off = "\033[0m" if color else ""
        self.flags: list[tuple[float, float, bool]] = []
        self.segments = 0  # VAD segments seen
        self.flagging = False  # whether any record carried a singing flag
        self.ended = False  # saw stream_end
        self._segment_start = 0.0
        self._segment_singing = False

    def mark(self, text: str) -> str:
        return f"{self.on}♪ {text}{self.off}"

    def handle(self, record: dict) -> None:
        kind = record.get("type")
        if kind == "segment_start":
            self.segments += 1
            self._segment_start = record["timestamp_ms"] / 1000
            self._segment_singing = bool(record.get("possible_singing"))
            self.flagging = self.flagging or record.get("possible_singing") is not None
        elif kind == "segment_end":
            self.flags.append((self._segment_start, record["timestamp_ms"] / 1000, self._segment_singing))
        elif kind == "transcript":
            line = f"[{record['start_formatted']} -> {record['end_formatted']}] {record['text']}"
            print(self.mark(line) if record.get("possible_singing") else f"  {line}", flush=True)
        elif kind == "stream_end":
            self.ended = True

    def print_ranges(self) -> None:
        print()
        if not self.segments:
            print("No speech segments found.")
            return
        if not self.flagging:
            print("No singing flags in the input (run transcribe with --flag-singing).")
            return
        ranges = singing_ranges(self.flags)
        if not ranges:
            print("No possible singing found.")
            return
        print("Possible singing:")
        for start, end, count in ranges:
            print(self.mark(f"{format_timestamp(start)} -> {format_timestamp(end)} "
                            f"({count} segment{'s' if count != 1 else ''})"))


def stem_of_partial(partial: str) -> str:
    """``/dir/<stem>.singing[-N].jsonl.partial`` -> ``<stem>``."""
    m = re.fullmatch(r"(.*)\.singing(?:-\d+)?\.jsonl" + re.escape(PARTIAL_SUFFIX), os.path.basename(partial))
    if not m:
        raise SystemExit(f"error: not a .singing.jsonl.partial file: {partial}")
    return m.group(1)


def format_stdin(source: str | None, defer_finalize: str | None) -> int:
    """Save and print the JSONL on stdin; return the exit status."""
    # Ctrl-C stops the upstream processes; keep reading so nothing they sent is lost.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    stem = output_stem(source)
    printer = TranscriptPrinter(sys.stdout.isatty() and "NO_COLOR" not in os.environ)
    with open_partial_jsonl(stem) as jsonl_file:
        partial = jsonl_file.name
        print(f"Writing JSONL to {partial} (renamed when the stream ends)", file=sys.stderr, flush=True)
        for line in sys.stdin:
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

    printer.print_ranges()
    if not printer.ended:
        print(f"\nStream stopped before its end; partial JSONL kept at {partial}")
        return 1
    if defer_finalize is not None:
        with open(defer_finalize, "w", encoding="utf-8") as f:
            f.write(partial)
        return 0
    print(f"\nJSONL saved to {finalize_jsonl(partial, stem)}")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Format transcribe --stdin --flag-singing JSONL from stdin, highlighting singing.",
        epilog="Usually run through scripts/test_singing.sh SOURCE.",
    )
    parser.add_argument("source", nargs="?", help="audio file or URL, only used to name the JSONL")
    parser.add_argument("--defer-finalize", metavar="FILE",
                        help="on a complete stream, write the .partial path to FILE instead of renaming it")
    parser.add_argument("--finalize", metavar="PARTIAL",
                        help="rename a finished .partial file to its final name, then exit (reads no stdin)")
    args = parser.parse_args()

    if args.finalize is not None:
        if args.source is not None or args.defer_finalize is not None:
            parser.error("--finalize takes no other arguments")
        print(f"\nJSONL saved to {finalize_jsonl(args.finalize, stem_of_partial(args.finalize))}")
        return
    if sys.stdin.isatty():
        parser.error("pipe transcribe --stdin JSONL into this, or use scripts/test_singing.sh SOURCE")
    sys.exit(format_stdin(args.source, args.defer_finalize))


if __name__ == "__main__":
    main()
