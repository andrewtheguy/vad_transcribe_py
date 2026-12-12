#!/usr/bin/env bash
# Transcribe any source ffmpeg can read and highlight the lines flagged as singing.
#
# Usage: scripts/test_singing.sh SOURCE [LANGUAGE [BACKEND]]
#
# SOURCE is anything ffmpeg reads: a file, an http(s) URL, or a live stream such
# as an HLS .m3u8 (stop it with Ctrl-C). Runs
#
#   ffmpeg ... -f wav - | vad-transcribe-py transcribe --stdin --flag-singing ... | test_singing.py
#
# with BACKEND (a transcribe --backend name; default qwen-asr-mlx) at that
# backend's default model, in LANGUAGE (a transcribe --language code, such as yue
# for Cantonese; default en), Chinese text as traditional. Works from any directory.
# Prints only transcript lines (singing ones marked with ♪) and the singing ranges;
# ffmpeg and transcribe logs go to a temp file, shown only if one fails. The JSONL is written
# in the current directory as <name>.singing.jsonl.partial and renamed to
# <name>.singing.jsonl (.singing-2.jsonl and so on if that exists) once the stream
# ends and every stage exited 0; an interrupted or failed run keeps the .partial file.
set -uo pipefail
if [[ $# -lt 1 || $# -gt 3 || $1 == -h || $1 == --help ]]; then
    echo "usage: scripts/test_singing.sh SOURCE [LANGUAGE [BACKEND]]   (a file or URL ffmpeg can read; LANGUAGE defaults to en, BACKEND to qwen-asr-mlx)" >&2
    exit 2
fi
repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source=$1
language=${2:-en}
backend=${3:-qwen-asr-mlx}
formatter=(uv run --quiet --project "$repo" python "$repo/scripts/test_singing.py")
# Explicit templates: GNU mktemp rejects `-t name` without X placeholders.
tmp="${TMPDIR:-/tmp}"
log="$(mktemp "$tmp/test_singing.XXXXXX")" || exit 1
# The formatter writes the .partial path here when the JSONL ends with stream_end,
# but transcribe writes stream_end on any EOF, even when ffmpeg failed partway,
# so only this script decides, from every stage's status, whether to finalize.
partial_path="$(mktemp "$tmp/test_singing_partial.XXXXXX")" || exit 1
trap 'rm -f "$partial_path"' EXIT

echo "Loading $backend and transcribing $source in $language (singing lines marked with ♪)" >&2
# Ctrl-C reaches every process in the pipeline; let this script outlive it to clean up.
trap ':' INT
{
    ffmpeg -nostdin -loglevel error -i "$source" -ac 1 -ar 16000 -f wav - \
        | HF_HUB_DISABLE_PROGRESS_BARS=1 uv run --quiet --project "$repo" vad-transcribe-py transcribe \
            --stdin --backend "$backend" --language "$language" --chinese-conversion traditional \
            --flag-singing \
        | "${formatter[@]}" --defer-finalize "$partial_path" -- "$source" 2>&3
    status=("${PIPESTATUS[@]}")
} 3>&2 2>"$log"
partial="$(cat "$partial_path")"  # empty unless the formatter saw stream_end

# 130 = stopped by Ctrl-C.
for s in "${status[@]}"; do
    if [[ $s -eq 130 ]]; then
        rm -f "$log"
        [[ -n $partial ]] && echo "Interrupted; partial JSONL kept at $partial"
        exit 130
    fi
done
if [[ ${status[0]} -ne 0 || ${status[1]} -ne 0 ]]; then
    echo "ffmpeg/transcribe exited with status ${status[0]}/${status[1]}; last lines of their log ($log):" >&2
    tail -n 20 "$log" >&2
    [[ -n $partial ]] && echo "Not finalized; partial JSONL kept at $partial"
    exit 1
fi
rm -f "$log"
if [[ ${status[2]} -ne 0 ]]; then
    exit "${status[2]}"  # the formatter already said the .partial file was kept
fi
"${formatter[@]}" --finalize "$partial"  # not exec: the EXIT trap must still run
