#!/usr/bin/env bash
# Transcribe an audio file with --flag-singing to try out singing detection.
#
# Usage: scripts/test_singing.sh AUDIO_FILE [extra transcribe options...]
#
# Defaults: --backend qwen-asr-mlx --language yue --chinese-conversion traditional.
# Extra options come after the defaults, so they override them, e.g.
#   scripts/test_singing.sh episode.mp3 --language en --chinese-conversion none
#   scripts/test_singing.sh episode.mp3 --singing-threshold 0.6
#
# Progress and transcript lines go to the terminal. Segments flagged as
# possible singing, their transcript lines, and the final singing-range summary
# are highlighted (bold magenta with a leading note symbol; color only on a
# terminal, and not when NO_COLOR is set). The JSONL transcript is written to a
# new temp file, printed at the end. Works from any directory.
set -euo pipefail

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit $(( $# < 1 ? 1 : 0 ))
fi

audio="$1"
shift
if [[ ! -f "$audio" ]]; then
    echo "error: audio file not found: $audio" >&2
    exit 1
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
tmp_dir="${TMPDIR:-/tmp}"
output="$(mktemp "${tmp_dir%/}/singing-test.XXXXXX")"
mv "$output" "$output.jsonl"
output="$output.jsonl"

if [[ -t 2 && -z "${NO_COLOR:-}" ]]; then
    on=$'\033[1;35m'
    off=$'\033[0m'
else
    on=""
    off=""
fi

# Mark singing in the log stream. A "[SINGING] Segment N" line flags the current
# VAD segment, so its transcript lines ("[hh:mm:ss.mmm -> ...]") are marked
# until the next "[VAD] Segment" line. The end-of-run "[SINGING]" summary lines
# are marked too. transcribe writes the JSONL to --output, so its stdout is
# empty and only the log is filtered.
highlight_singing() {
    awk -v on="$on" -v off="$off" '
        /^\[VAD\] Segment / { singing = 0 }
        /^\[SINGING\] Segment / { singing = 1 }
        /^\[SINGING\]/ || (singing && /^\[[0-9][0-9]:[0-9][0-9]:/) {
            print on "♪ " $0 off
            fflush()
            next
        }
        { print; fflush() }
    '
}

uv run --project "$repo" vad-transcribe-py transcribe \
    --file "$audio" \
    --output "$output" \
    --backend qwen-asr-mlx \
    --language yue \
    --chinese-conversion traditional \
    --flag-singing \
    "$@" 2>&1 | highlight_singing >&2

echo "Transcript: $output" >&2
