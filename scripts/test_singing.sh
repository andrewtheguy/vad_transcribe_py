#!/usr/bin/env bash
# Transcribe an audio file and highlight the transcript lines flagged as singing.
#
# Usage: scripts/test_singing.sh AUDIO_FILE
#
# Works from any directory. Uses qwen-asr-mlx, Cantonese, traditional Chinese.
# Prints only transcript lines (singing ones marked with ♪) and the singing ranges,
# and saves the JSONL to a new temp file whose path it prints.
set -euo pipefail
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
exec uv run --quiet --project "$repo" python "$repo/scripts/test_singing.py" "$@"
