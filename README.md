# VAD Transcribe - File Transcription Tool

**VAD Transcribe** is a file-based audio transcription tool that combines voice activity detection (VAD) with AI-powered transcription. It uses [Silero VAD](https://github.com/snakers4/silero-vad), run by [vad_rust](https://github.com/andrewtheguy/vad_rust) (Rust, on Burn), to intelligently detect speech segments and offers several transcription backends, selected with `--backend` (model override with `--model`):

- [Whisper](https://huggingface.co/openai/whisper-large-v3-turbo) (default, `--backend whisper`) - OpenAI's Whisper large-v3-turbo via HuggingFace Transformers, multilingual ASR. Default model: `large-v3-turbo` (`--model` takes other Whisper model names, HF repo IDs, or a local directory)
- [Moonshine](https://github.com/usefulsensors/moonshine) (`--backend moonshine`) - Fast ONNX-based ASR models (English: streaming, Chinese/Spanish: non-streaming). Auto-downloaded on first use. Requires `--language`; the model is auto-selected (`small-streaming` for English, `base` for Chinese/Spanish).
- [Qwen3-ASR (Rust)](https://github.com/andrewtheguy/qwencandle/releases/tag/v0.0.14) (`--backend qwen-asr-rs`) - Qwen3-ASR via qwencandle Rust bindings (PyO3), supports CPU/Metal/CUDA. On Linux x86_64 its CUDA build (`+cu130`) is installed, which runs on the CPU when there is no NVIDIA GPU. `--model` is optional (qwencandle's default when omitted) and also accepts a local directory or GGUF file
- [Qwen3-ASR (MLX)](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-bf16) (`--backend qwen-asr-mlx`) - Qwen3-ASR via [mlx-audio](https://github.com/Blaizzy/mlx-audio) on Apple Silicon (Metal). Default model: `mlx-community/Qwen3-ASR-0.6B-bf16` (best accuracy per published WER benchmark)
- [GLM-ASR](https://huggingface.co/zai-org/GLM-ASR-Nano-2512) (`--backend glm-asr`) - Z.ai GLM-ASR Nano via HuggingFace Transformers. Default model: `zai-org/GLM-ASR-Nano-2512` (1.5B parameters per upstream model card, BF16)
- [GLM-ASR (MLX)](https://huggingface.co/mlx-community/GLM-ASR-Nano-2512-8bit) (`--backend glm-asr-mlx`) - GLM-ASR Nano via [mlx-audio](https://github.com/Blaizzy/mlx-audio) on Apple Silicon (Metal). Default model: `mlx-community/GLM-ASR-Nano-2512-8bit` (same 1.5B-parameter network as the upstream model, 8-bit MLX quantization, ~2.4 GB on disk)
- [Nemotron ASR](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b) (`--backend nemotron-asr`) - NVIDIA Nemotron 3.5 ASR (0.6B cache-aware FastConformer RNNT) via HuggingFace Transformers. Default model: `nvidia/nemotron-3.5-asr-streaming-0.6b`. Non-autoregressive, so it handles long VAD segments without hallucination loops. Segments longer than the model's ~400s input cap are decoded Whisper-style in overlapping 300s windows that each end at a sentence boundary, so VAD only has to drop long silences
- [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (`--backend cohere-transcribe`) - Cohere Transcribe 2 (2B Conformer encoder-decoder, Apache 2.0) run locally via HuggingFace Transformers; the same model as the [hosted demo](https://huggingface.co/spaces/CohereLabs/cohere-transcribe-2.0), with no API key. Default model: `CohereLabs/cohere-transcribe-2.0`; pass `--model CohereLabs/cohere-transcribe-2.0-nano` for the 450M model. 14 languages, word-level timing used for sentence timestamps, verbatim or clean transcripts (`--transcript-mode`). **No Cantonese**: `--language yue` is rejected
- [NVIDIA Whisper](https://build.nvidia.com/openai/whisper-large-v3) (`--backend nvidia-whisper`) - OpenAI whisper-large-v3 hosted by NVIDIA via Riva gRPC (no local GPU required). `--model` is ignored. Optional dep: `uv sync --extra nvidia-whisper`. Requires `NVIDIA_API_KEY` in `.env`.

## Features

- **Streaming Audio Processing**: Audio is streamed from ffmpeg - never loads full file into memory
- **Smart Voice Detection**: Uses Silero VAD to detect speech segments
- **Flexible Backend Selection**: Choose between Whisper (default), Moonshine, Qwen3-ASR (Rust/MLX), GLM-ASR (Transformers/MLX), Nemotron ASR, or Cohere Transcribe backends
- **File Transcription**: Process audio files to JSON transcripts
- **Split Mode**: Save detected speech segments as Opus files
- **Multi-language Support**: Supports all languages available in OpenAI Whisper models
- **CLI-Based**: Simple command-line interface for batch processing

## Quick Start

### Prerequisites

- Python 3.14+
- On Linux, glibc 2.34 or newer (Debian 12, Ubuntu 22.04, RHEL 9), which the `vad_rust` wheel needs
- [uv](https://docs.astral.sh/uv/) - Fast Python package manager
- ffmpeg - Only needed for file-based operations (not required for stdin WAV input)

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install ffmpeg (macOS)
brew install ffmpeg

# Install ffmpeg (Ubuntu/Debian)
sudo apt install ffmpeg
```

### Installation

To install globally and run `vad-transcribe-py` directly:

```bash
# From GitHub Pages index (recommended)
uv tool install --extra-index-url https://andrewtheguy.github.io/vad_transcribe_py/simple/ 'vad-transcribe-py==VERSION'

# From GitHub release wheel directly
uv tool install "vad-transcribe-py @ https://github.com/andrewtheguy/vad_transcribe_py/releases/download/VERSION/vad_transcribe_py-VERSION-py3-none-any.whl"

# Or from GitHub source directly
uv tool install "vad-transcribe-py @ git+https://github.com/andrewtheguy/vad_transcribe_py.git@(ref, tag or branch)"

# Or from local clone
uv tool install "."
```

After installation:

```bash
vad-transcribe-py transcribe --file audio.wav --language en
vad-transcribe-py split --file audio.wav
```

To run from a local checkout without installing, point `uv run --project` at the clone. This works from any directory, so relative paths like `--file audio.wav` resolve against where you run it, not the checkout:

```bash
uv run --project /path/to/vad_transcribe_py vad-transcribe-py transcribe --file audio.wav --language en
```

### Development

```bash
# Clone the repository
git clone https://github.com/andrewtheguy/vad_transcribe_py.git
cd vad_transcribe_py

# Install all dependencies
uv sync
```

For development, run commands with `uv run`:

```bash
uv run vad-transcribe-py transcribe --file audio.wav --language en

uv run vad-transcribe-py split --file audio.wav
```

---

## Transcribe Command

Transcribe audio to text using Whisper models with optional VAD segmentation.

```bash
vad-transcribe-py transcribe (--file PATH | --stdin) [OPTIONS]
```

### Transcribe Options

- `--file PATH`: Path to audio file (mutually exclusive with --stdin)
- `--stdin`: Read WAV audio (mono, 16kHz) from stdin (mutually exclusive with --file). Accepts 16-bit PCM, 32-bit PCM, or 32-bit float WAV. Always uses VAD, always outputs JSONL to stdout.
- `--output PATH`: Output path for JSONL transcript (default: stdout)
- `--language LANG`: Language code for transcription (required for moonshine, optional for other backends which auto-detect when omitted)
- `--model MODEL`: Model name (auto-selected if omitted). Defaults: `large-v3-turbo` → `openai/whisper-large-v3-turbo` (whisper), `zai-org/GLM-ASR-Nano-2512` (glm-asr), `mlx-community/Qwen3-ASR-0.6B-bf16` (qwen-asr-mlx), `mlx-community/GLM-ASR-Nano-2512-8bit` (glm-asr-mlx), `nvidia/nemotron-3.5-asr-streaming-0.6b` (nemotron-asr), `CohereLabs/cohere-transcribe-2.0` (cohere-transcribe); moonshine picks `small-streaming` for English and `base` for Chinese/Spanish.
    - **Local directory paths** are accepted by **whisper**, **qwen-asr-rs**, **glm-asr**, **nemotron-asr**, and **cohere-transcribe**.
    - **GGUF files** are accepted only by **qwen-asr-rs** (qwencandle resolves the format from the path).
- `--backend {whisper, moonshine, qwen-asr-rs, qwen-asr-mlx, glm-asr, glm-asr-mlx, nemotron-asr, cohere-transcribe, nvidia-whisper}`: Transcription backend (default: `whisper`). `nvidia-whisper` calls the hosted whisper-large-v3 endpoint at `build.nvidia.com` and requires `NVIDIA_API_KEY` in `.env` (see [NVIDIA Whisper backend](#nvidia-whisper-backend)).
- `--chinese-conversion {none, simplified, traditional}`: Chinese character conversion for zh/yue languages (default: none)
- `--threads N`: Number of CPU threads for inference (default: `min(2, cpu_count)` for moonshine, none for other backends). For qwen-asr-rs, sets the `RAYON_NUM_THREADS` environment variable. Ignored by qwen-asr-mlx, glm-asr-mlx, and glm-asr.
- `--device {cpu, mps, metal, cuda}`: Device for whisper, qwen-asr-rs, glm-asr, nemotron-asr, and cohere-transcribe backends (default: auto-detect cuda > mps > cpu). Not supported by moonshine. The qwen-asr-mlx and glm-asr-mlx backends always use Metal and ignore this flag.
- `--no-condition`: Disable conditioning on previous segment output (whisper, qwen-asr-rs, and qwen-asr-mlx backends; ignored by glm-asr, glm-asr-mlx, nemotron-asr, and cohere-transcribe, which do not support conditioning)
- `--no-sub-timestamps`: Disable sub-sentence timestamp splitting (whisper, nemotron-asr, and cohere-transcribe backends)
- `--transcript-mode {verbatim, clean}`: Transcript style for the cohere-transcribe backend (default: `verbatim`, which keeps fillers such as "uh" and repeated words; `clean` leaves them out). Rejected for other backends
- `--speech-threshold FLOAT`: VAD speech detection threshold 0.0-1.0 (default: 0.5). Lower it (e.g. `0.1`) for quiet or far-field recordings, such as a room mic picking up a distant speaker, where VAD otherwise finds no speech segments.
- `--flag-singing`: Find where singing starts and ends inside VAD segments and write it to the JSONL (`singing_start` / `singing_end` records, plus `singing_prob` and `possible_singing` on each transcript line) and to stderr. Off by default. See [Singing Detection](#singing-detection).
- `--singing-threshold FLOAT`: Singing probability 0.0-1.0 at which `--flag-singing` starts a singing range (default: 0.5)
- `--singing-hold-threshold FLOAT`: Singing probability 0.0-1.0 a singing range needs to stay open, at most `--singing-threshold` (default: 0.4)

VAD soft/hard limits are set automatically per backend (Whisper: 6s soft / 60s hard — drops to 30s hard with `--no-sub-timestamps`, NVIDIA Whisper: 6s / 30s, Moonshine streaming: 6s / 60s, Moonshine non-streaming: 6s / 9s, Qwen3-ASR Rust/MLX: 30s / 60s, GLM-ASR (Transformers/MLX): 30s / 60s, Cohere Transcribe: 6s / 30s, Nemotron ASR: 1500s / 1800s). A segment ends at a 2s silence; short pauses are merged in, so segments grow across sentences. If a segment reaches the hard limit, it is cut WhisperX-style at the longest pause between the soft and hard limit (or at the lowest speech-probability point if there is no pause), and the remaining audio carries over into the next segment. Nemotron ASR does not rely on the VAD cut: it splits long segments itself at sentence boundaries (see below). Its segments end only at a 4s silence (quiet speech can score as silence for a couple of seconds), and its 30-minute hard limit only bounds buffered audio and output latency. Apart from `--speech-threshold`, use the `split` command for manual VAD tuning.

### Transcribe Examples

**Transcribe audio file with VAD to stdout (streaming JSONL):**
```bash
uv run vad-transcribe-py transcribe --file audio.wav --language en
```

**Transcribe to file:**
```bash
uv run vad-transcribe-py transcribe --file audio.wav --output transcript.jsonl --language en
```

**Transcribe a quiet or far-field recording (lower the VAD threshold when it finds 0 speech segments):**
```bash
uv run vad-transcribe-py transcribe --file room_mic.mov --language en --speech-threshold 0.1
```

**Transcribe from stdin (mono 16kHz WAV — always uses VAD, outputs to stdout in JSONL format):**
```bash
# Pipe WAV audio from ffmpeg (16-bit PCM, 32-bit PCM, or 32-bit float all accepted)
ffmpeg -loglevel error -i video.mp4 -ac 1 -ar 16000 -f wav - | uv run vad-transcribe-py transcribe --stdin --language en

# Float32 WAV — no conversion needed, ffmpeg not required and can be replaced by other commands
ffmpeg -loglevel error -i video.mp4 -ac 1 -ar 16000 -f wav -acodec pcm_f32le - | uv run vad-transcribe-py transcribe --stdin --language en

# Or from an existing WAV file
cat audio.wav | uv run vad-transcribe-py transcribe --stdin --language en
```

**Use Moonshine backend (auto-selects model by language, ONNX models downloaded on first use):**
```bash
# English — uses small-streaming by default
uv run vad-transcribe-py transcribe --file audio.wav --backend moonshine --language en

# Chinese — uses base by default
uv run vad-transcribe-py transcribe --file audio.wav --backend moonshine --language zh

# Spanish — uses base by default
uv run vad-transcribe-py transcribe --file audio.wav --backend moonshine --language es

# Or specify model explicitly
uv run vad-transcribe-py transcribe --file audio.wav --backend moonshine --model tiny --language en
```

**Use Qwen3-ASR backend (auto-detects language when --language is omitted):**
```bash
# Via Rust bindings (qwencandle), supports CPU/Metal/CUDA
uv run vad-transcribe-py transcribe --file audio.wav --backend qwen-asr-rs
uv run vad-transcribe-py transcribe --file audio.wav --backend qwen-asr-rs --device metal

# Via MLX (Apple Silicon only, default model: mlx-community/Qwen3-ASR-0.6B-bf16)
uv run vad-transcribe-py transcribe --file audio.wav --backend qwen-asr-mlx

# Override MLX quantization (bf16 default, or 8bit/6bit/5bit/4bit for smaller/faster)
uv run vad-transcribe-py transcribe --file audio.wav --backend qwen-asr-mlx \
    --model mlx-community/Qwen3-ASR-0.6B-8bit
```

**Use GLM-ASR backend (auto-detects language when --language is omitted):**
```bash
uv run vad-transcribe-py transcribe --file audio.wav --backend glm-asr
uv run vad-transcribe-py transcribe --file audio.wav --backend glm-asr --language en
uv run vad-transcribe-py transcribe --file audio.wav --backend glm-asr --device cuda
```

**Use Nemotron ASR backend (long segments, sentence-level timestamps from RNNT token durations; fp16 on MPS/CUDA):**

VAD only drops silences of 4s or more. Each speech segment (up to 30 minutes) is decoded in 300s windows: a window keeps the sentences that finish before a pause in its second half, and the next window starts 4s before that cut, so no sentence is split across windows. Output lines are sentences; a sentence longer than 30s (the model sometimes leaves out punctuation) is split at its longest pauses.
```bash
uv run vad-transcribe-py transcribe --file audio.wav --backend nemotron-asr --language en
```

**Use Cohere Transcribe backend (sentence-level timestamps from the model's word timing; bf16 on CUDA, fp16 on MPS, fp32 on CPU):**
```bash
uv run vad-transcribe-py transcribe --file audio.wav --backend cohere-transcribe --language en

# Omit --language to let the model detect it (less reliable on clips under 4s)
uv run vad-transcribe-py transcribe --file audio.wav --backend cohere-transcribe

# The 450M Nano model, without fillers and repeated words
uv run vad-transcribe-py transcribe --file audio.wav --backend cohere-transcribe \
    --model CohereLabs/cohere-transcribe-2.0-nano --transcript-mode clean
```

**Use GLM-ASR (MLX) backend on Apple Silicon (Metal-only, 8-bit quantized by default):**
```bash
uv run vad-transcribe-py transcribe --file audio.wav --backend glm-asr-mlx
```

**Use a different Whisper model:**
```bash
uv run vad-transcribe-py transcribe --file audio.wav --model large-v3
```

#### NVIDIA Whisper backend

The `nvidia-whisper` backend calls OpenAI whisper-large-v3 hosted on `build.nvidia.com` via Riva gRPC. No local GPU is needed; audio segments are uploaded per VAD chunk.

```bash
# 1. Install the optional dep (pulls in nvidia-riva-client and grpc).
uv sync --extra nvidia-whisper

# 2. Get a key at https://build.nvidia.com/openai/whisper-large-v3 and put it in .env:
cp .env.example .env
# then edit .env and set NVIDIA_API_KEY=nvapi-...

# 3. Transcribe.
uv run vad-transcribe-py transcribe --file audio.wav --backend nvidia-whisper --language en

# Omit --language for Riva auto-detect (sends language_code=multi):
uv run vad-transcribe-py transcribe --file audio.wav --backend nvidia-whisper
```

`--model`, `--device`, and `--threads` are ignored for this backend (server-side execution, fixed function-id).

### Transcribe Output Format (JSONL)

Transcription outputs streaming JSONL (one JSON object per line). Each entry has a `type` field:

```jsonl
{"type": "stream_start"}
{"type": "segment_start", "timestamp_ms": 500, "timestamp_formatted": "00:00:00.500"}
{"type": "transcript", "id": "019b...", "start_ms": 500, "start_formatted": "00:00:00.500", "text": "Hello world", "end_ms": 2300, "end_formatted": "00:00:02.300", "prompt_retry": false, "repetition_patterns_clipped": [], "singing_prob": null, "possible_singing": null}
{"type": "segment_end", "timestamp_ms": 2300, "timestamp_formatted": "00:00:02.300"}
{"type": "segment_start", "timestamp_ms": 3100, "timestamp_formatted": "00:00:03.100"}
{"type": "transcript", "id": "019b...", "start_ms": 3100, "start_formatted": "00:00:03.100", "text": "This is a test", "end_ms": 5800, "end_formatted": "00:00:05.800", "prompt_retry": false, "repetition_patterns_clipped": [], "singing_prob": null, "possible_singing": null}
{"type": "segment_end", "timestamp_ms": 5800, "timestamp_formatted": "00:00:05.800"}
{"type": "stream_end"}
```

- `stream_start` / `stream_end`: Marks the beginning and end of the transcription stream
- `segment_start`: Marks the beginning of a VAD-detected speech segment
- `transcript`: Contains the transcribed text with start/end timestamps, `prompt_retry`, `repetition_patterns_clipped`, `singing_prob`, and `possible_singing`. The singing fields are `null` unless `--flag-singing` is set; then `singing_prob` is the singing score averaged over the line's own start and end, and `possible_singing` is whether most of the line lies inside a singing range.
- `singing_start` / `singing_end`: Only with `--flag-singing`. See [Singing Detection](#singing-detection).
- `segment_end`: Marks the end of a VAD-detected speech segment
- `*_formatted`: Human-readable timestamps in `hh:mm:ss.ms` format

### Singing Detection

Silero VAD treats sung vocals over a backing track as speech, so songs inside podcasts get transcribed as if they were speech. `--flag-singing` scores every VAD segment with the AudioSet classifier [`MIT/ast-finetuned-audioset-10-10-0.4593`](https://huggingface.co/MIT/ast-finetuned-audioset-10-10-0.4593) before it is transcribed. The model is downloaded from Hugging Face on first use.

Each segment is cut into equal spans of at most 2.5 s, and each span is scored by the 10 s window of stream audio centred on it. The window takes in the audio around the segment as well (up to 5 s either side, from the last 30 s of stream audio kept for this), so a short segment, such as one sung line, is judged with the song around it rather than with padding. Per window, the score is `max(top singing-class score, Music × (1 − Speech))`. AST seldom gives soft songs a high `Singing` score, but it rates them `Music` high and `Speech` ≈ 0. Speech over a music bed (intros, ads, radio drama) scores high on both `Music` and `Speech`, so it stays low. Purely instrumental music is usually not a VAD segment, so it is not scored. Unaccompanied singing (a cappella) is not targeted and may score low. Code: `vad_transcribe_py/singing_detector.py`.

A singing range opens at a span scoring at least `--singing-threshold` (0.5) and stays open while spans score at least `--singing-hold-threshold` (0.4). Its start is moved back over the spans just before it that also score at least the hold threshold, so a song that begins quietly is marked from where it begins; this goes back no further than the start of the VAD segment, because the lines of earlier segments are already written. The scores alone put a start seconds off, as each window also hears what comes next, so the start is then placed by the audio: at the start of the segment if that is at most 3 s before, else at the end of the longest pause (at least 0.2 s) within 5 s, if there is one. On AM radio, for example, a song scores about 0.45–0.7 throughout while talk over a music bed stays under about 0.35, so a single 0.5 threshold would break the song into pieces. Singing can start or end anywhere in a segment. Expect starts and ends to be off by a few seconds at times, and by more where talk over loud music runs into a song. The JSONL gets a `singing_start` record where a range starts and a `singing_end` record where it ends:

```jsonl
{"type": "segment_start", "timestamp_ms": 495296, "timestamp_formatted": "00:08:15.296"}
{"type": "singing_start", "timestamp_ms": 500384, "timestamp_formatted": "00:08:20.384"}
{"type": "transcript", ..., "singing_prob": 0.91, "possible_singing": true}
{"type": "segment_end", "timestamp_ms": 525408, "timestamp_formatted": "00:08:45.408"}
...
{"type": "singing_end", "timestamp_ms": 684512, "timestamp_formatted": "00:11:24.512", "start_ms": 500384, "start_formatted": "00:08:20.384", "singing_prob": 0.88}
```

A song broken up by pauses or instrumental bars spans several VAD segments. A range that holds to the end of one segment and at the start of the next stays one range, so its `singing_end` is only written once the audio after it has been scored: in the next segment, or just before `stream_end`. It may therefore come after later `segment_start` records. Its `timestamp_ms` is where singing ended, and it repeats the range's start and mean score (`singing_prob`), so it can be read on its own. Within a segment, the `singing_start` and `singing_end` records that fall inside it come right after its `segment_start`, before its transcript lines. A `--stdin` run stopped with Ctrl-C still closes an open range; a file run stopped with Ctrl-C ends abruptly (no `stream_end`), and may leave a `singing_start` without its `singing_end`.

The same starts and ends go to stderr while transcribing, and the ranges are listed when the stream ends:

```text
[SINGING] Singing started at 00:08:20.384
[SINGING] Singing ended at 00:11:24.512 (started 00:08:20.384, p=0.88)
[SINGING] Possible singing (threshold 0.50, hold 0.40):
[SINGING]   00:08:20.384 -> 00:11:24.512 (184.1s, p=0.88)
```

To try it, `scripts/test_singing.py SOURCE [--language LANG] [--backend NAME] [--model NAME] [--chinese-conversion MODE]` takes a file or URL ffmpeg can read and works from any directory when run through `uv run --project`. It transcribes in `--language` (default `en`) with `--backend` (default `qwen-asr-mlx`) at `--model` (default: that backend's default model), writes Chinese as `--chinese-conversion` (default `traditional`), and prints only the transcript lines, marking the ones flagged as singing with `♪` (bold magenta on a terminal) and where singing starts and ends, followed by the singing ranges. Logs are hidden unless ffmpeg or transcribe fails. The JSONL transcript is saved in the current directory as `<audio name>.singing.jsonl`, or `.singing-2.jsonl` and so on if that file exists, so nothing is overwritten. Its path is printed at the start and the end.

```bash
uv run --project /path/to/vad_transcribe_py python /path/to/vad_transcribe_py/scripts/test_singing.py episode.mp3 --language yue
```

```text
  [00:07:11.296 -> 00:07:50.080] 咦，聽落係唔淨止身體好咁簡單…
♪ --- singing starts at 00:08:20.384 ---
♪ [00:08:20.384 -> 00:08:25.408] 一朵花，我係。
…
♪ [00:11:14.336 -> 00:11:24.512] 在其中，我自在，我放下，我自在。
♪ --- singing ends at 00:11:24.512 ---
  [00:11:27.840 -> 00:11:59.424] 大家認唔認得把聲啊？…

Possible singing:
♪ 00:08:20.384 -> 00:11:24.512 (p=0.88)

JSONL saved to /Users/you/tmp/episode.singing.jsonl
```

---

## Split Command

Split audio into separate files based on VAD-detected speech segments (no transcription).

```bash
vad-transcribe-py split (--file PATH | --url URL) [OPTIONS]
```

### Split Options

- `--file PATH`: Path to audio file (mutually exclusive with --url)
- `--url URL`: URL to audio file (mutually exclusive with --file). Live streams not supported because there is no real use case for this.
- `--preserve-sample-rate`: Preserve original sample rate (default: downsample to 16kHz)
- `--format {opus, wav}`: Output format (default: opus)

**VAD tuning options** (split command only, except `--speech-threshold`, which transcribe also accepts; transcribe uses backend-specific defaults for the rest):
- `--min-speech-seconds FLOAT`: Minimum speech duration in seconds (default: 3.0)
- `--soft-limit-seconds FLOAT`: Earliest point at which a segment that reaches the hard limit may be cut; the cut goes at the longest pause between soft and hard limit (default: 60.0)
- `--hard-limit-seconds FLOAT`: Maximum speech segment duration in seconds (default: 120.0)
- `--speech-threshold FLOAT`: VAD speech detection threshold 0.0-1.0 (default: 0.5)
- `--min-silence-duration-ms INT`: Minimum silence duration in ms to end segment (default: 2000)
- `--look-back-seconds FLOAT`: Look-back buffer in seconds for segment start (default: 0.5)

### Split Examples

**Split audio by VAD into Opus segments:**
```bash
uv run vad-transcribe-py split --file audio.wav
# Outputs to tmp/audio/
```

**Split with preserved sample rate:**
```bash
uv run vad-transcribe-py split --file audio.wav --preserve-sample-rate
```

**Split to WAV format:**
```bash
uv run vad-transcribe-py split --file audio.wav --format wav
```

### Split Output Format

Detected speech segments are saved as Opus files (16kbps mono) to `tmp/(filename)/`:

```
tmp/audio/
  segment_0000_500ms_2300ms.opus
  segment_0001_3100ms_5800ms.opus
  ...
```

**Why Opus at 16kbps?** The split command is designed for speech processing workflows (e.g., feeding segments to transcription APIs, archiving spoken content, or reviewing detected speech). Opus with `-application voip` mode is optimized specifically for speech, delivering clear and intelligible audio at just 16kbps mono. This is not intended for high-fidelity audio preservation—use `--format wav` if you need lossless output.

---

## Supported Languages

Language support varies by backend:

- **Whisper**: All languages available in OpenAI Whisper models
- **Moonshine**: English (`en`), Chinese (`zh`), Spanish (`es`)
- **Qwen3-ASR (Rust) / Qwen3-ASR (MLX)**: 30 languages — `zh`, `en`, `yue`, `ar`, `de`, `fr`, `es`, `pt`, `id`, `it`, `ko`, `ru`, `th`, `vi`, `ja`, `tr`, `hi`, `ms`, `nl`, `sv`, `da`, `fi`, `pl`, `cs`, `fil`, `fa`, `el`, `ro`, `hu`, `mk`
- **GLM-ASR**: Uses the same explicit language-code set as Qwen3-ASR when `--language` is provided; omit `--language` to use the model's default transcription prompt
- **Nemotron ASR**: Accepts the model's locale keys (`en`, `en-US`, `de-DE`, …) and bare codes such as `zh`/`ja` (mapped to the first matching locale); omit `--language` for automatic detection. Production-quality for ~30 of its 40 locales — see the model card

- **Cohere Transcribe**: 14 languages — `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh` (Mandarin); omit `--language` for automatic detection. **Cantonese is not supported**: `--language yue` (also `zh-HK`, `zh-yue`) exits with an error instead of transcribing as Mandarin. With `--language` omitted, Cantonese audio is not detected and comes out as wrong Mandarin text, so use whisper, qwen-asr-rs, qwen-asr-mlx, or glm-asr for Cantonese

**Chinese Character Conversion:** For Chinese language codes (`zh` and `yue`), you can optionally convert characters using `--chinese-conversion`:
- `none` (default): No conversion, output as-is from Whisper
- `simplified`: Convert to Simplified Chinese (zh-Hans)
- `traditional`: Convert to Traditional Chinese (zh-Hant)

Conversion is powered by [zhconv-rs](https://github.com/Xmader/zhconv-rs).

## Performance Notes

- **Whisper** backend: Best for multilingual transcription, 60-second hard limit per segment by default — HF Transformers does sequential long-form decoding by stitching 30s native windows internally when `return_timestamps=True`. Passing `--no-sub-timestamps` switches to single-window inference and the limit drops back to 30s.
- **NVIDIA Whisper** backend: Hosted whisper-large-v3 via Riva gRPC, 30-second hard limit per segment to stay under the NVCF 60s request timeout
- **Moonshine** backend: Fast ONNX inference. English (streaming, 60s hard limit), Chinese/Spanish (non-streaming, 9s hard limit)
- **Qwen3-ASR (Rust)** backend: 30-language support via qwencandle Rust bindings, supports CPU/Metal/CUDA via `--device`, 60-second hard limit per segment
- **Qwen3-ASR (MLX)** backend: Same model via mlx-audio on Apple Silicon (Metal only, `--device` ignored). Default `mlx-community/Qwen3-ASR-0.6B-bf16` (2.29 % WER on LibriSpeech test-clean per published benchmark). 8-bit (`-8bit`) is near-lossless; 4-bit (`-4bit`) is fastest but with measurable WER loss.
- **GLM-ASR** backend: Transformers-based GLM-ASR Nano inference, supports CPU/MPS/CUDA via `--device`, 60-second hard limit per segment
- **GLM-ASR (MLX)** backend: Same 1.5B-parameter network as the Transformers backend, 8-bit MLX-quantized, served via mlx-audio on Apple Silicon (Metal only, `--device` ignored). Default `mlx-community/GLM-ASR-Nano-2512-8bit` (~2.4 GB on disk). English and Chinese; the model auto-detects language and `--language` is not forwarded.
- **Cohere Transcribe** backend: Transformers-based Cohere Transcribe 2 inference, supports CPU/MPS/CUDA via `--device`. 30-second hard limit per segment, which is what the model takes in one pass: its processor would split longer audio at the quietest point of the last 5s, which can fall mid-sentence. Word timing needs `torchaudio` (installed by default) and is skipped with `--no-sub-timestamps`
- Device auto-detected for torch-based backends (whisper, qwen-asr-rs, glm-asr, nemotron-asr, cohere-transcribe): CUDA > MPS > CPU. Override with `--device`. Moonshine uses ONNX runtime (CUDA or CPU).
- Larger Whisper models (e.g., `large-v3`) provide better accuracy but require more memory
- Moonshine supports English, Chinese, and Spanish only

## Development

### Running Tests

```bash
# Install dev dependencies
uv sync --group dev

# Lint
uv run ruff check

# Type check
uv run ty check

# Run tests
uv run pytest
```


## Requirements

- Whisper: HuggingFace model files (~1-3GB depending on model size) - downloaded automatically on first use
- Moonshine: ONNX model files (~10-100MB) - downloaded automatically from `download.moonshine.ai` on first use
- GLM-ASR: HuggingFace model files for `zai-org/GLM-ASR-Nano-2512` - downloaded automatically on first use
- Cohere Transcribe: HuggingFace model files for `CohereLabs/cohere-transcribe-2.0` (~4.3 GB on disk; ~0.9 GB for `CohereLabs/cohere-transcribe-2.0-nano`) - downloaded automatically on first use. Needs `transformers>=5.27.0`
- GLM-ASR (MLX): HuggingFace model files for `mlx-community/GLM-ASR-Nano-2512-8bit` (~2.4 GB on disk; same 1.5B-parameter network as the upstream model, 8-bit MLX-quantized) - downloaded automatically on first use (Apple Silicon only)

## Known Limitations

- File-based transcription only (no real-time/live transcription)
- Live streams not supported (URLs must have fixed duration)
- VAD enforces per-backend hard limits on segment duration by cutting at the best pause after the soft limit (60s Whisper / 30s with `--no-sub-timestamps`, 30s NVIDIA Whisper, 60s Moonshine streaming, 9s Moonshine non-streaming, 60s Qwen3-ASR Rust/MLX, 60s GLM-ASR Transformers/MLX, 30s Cohere Transcribe, 1800s Nemotron ASR — which decodes long segments in sentence-aligned 300s windows because the encoder caps offline input at ~400s)
- No database persistence (outputs to JSONL files or Opus segments)
- No web interface

## License

See LICENSE file for details.
