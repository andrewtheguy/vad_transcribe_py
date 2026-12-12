#!/usr/bin/env bash
# Transcribe any source ffmpeg can read and highlight the lines flagged as singing.
#
# Usage: scripts/test_singing.sh SOURCE
#
# SOURCE is anything ffmpeg reads: a file, an http(s) URL, or a live stream such
# as an HLS .m3u8 (stop it with Ctrl-C). Runs
#
#   ffmpeg ... -f wav - | vad-transcribe-py transcribe --stdin --flag-singing ... | test_singing.py
#
# with qwen-asr-mlx, Cantonese, traditional Chinese. Works from any directory.
# Prints only transcript lines (singing ones marked with ♪) and the singing ranges;
# ffmpeg and transcribe logs go to a temp file, shown only if one fails. The JSONL is written
# in the current directory as <name>.singing.jsonl.partial and renamed to
# <name>.singing.jsonl (.singing-2.jsonl and so on if that exists) once the stream
# ends; an interrupted run keeps the .partial file with everything received.
set -uo pipefail
if [[ $# -ne 1 || $1 == -h || $1 == --help ]]; then
    echo "usage: scripts/test_singing.sh SOURCE   (a file or URL ffmpeg can read)" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source=$1
log="$(mktemp -t test_singing)"

echo "Loading models and transcribing $source (singing lines marked with ♪)" >&2
# Ctrl-C reaches every process in the pipeline; let this script outlive it to clean up.
trap ':' INT
{
    ffmpeg -nostdin -loglevel error -i "$source" -ac 1 -ar 16000 -f wav - \
        | HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --quiet --project "$repo" vad-transcribe-py transcribe \
            --stdin --backend qwen-asr-mlx --language yue --chinese-conversion traditional \
            --flag-singing \
        | uv run --quiet --project "$repo" python "$repo/scripts/test_singing.py" "$source" 2>&3
    status=("${PIPESTATUS[@]}")
} 3>&2 2>"$log"

# 130 = stopped by Ctrl-C: the formatter already reported the kept .partial file.
for s in "${status[@]}"; do
    if [[ $s -eq 130 ]]; then
        rm -f "$log"
        exit 130
    fi
done
if [[ ${status[0]} -ne 0 || ${status[1]} -ne 0 ]]; then
    echo "ffmpeg/transcribe exited with status ${status[0]}/${status[1]}; last lines of their log ($log):" >&2
    tail -n 20 "$log" >&2
    exit 1
fi
rm -f "$log"
exit "${status[2]}"
