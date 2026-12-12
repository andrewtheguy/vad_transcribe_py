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
# Progress, [SINGING] lines, and the final singing-range summary go to the
# terminal. The JSONL transcript is written to a new temp file, printed at the end.
# Works from any directory.
set -euo pipefail

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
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

uv run --project "$repo" vad-transcribe-py transcribe \
    --file "$audio" \
    --output "$output" \
    --backend qwen-asr-mlx \
    --language yue \
    --chinese-conversion traditional \
    --flag-singing \
    "$@"

echo "Transcript: $output" >&2
