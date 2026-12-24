"""Cohere Transcribe 2 backend using HuggingFace Transformers.

The model (a Conformer encoder-decoder) times every word from the same encoder
pass it transcribes with, so each VAD segment is split into sentences with their
own timestamps. It covers 14 languages and has no Cantonese: ``yue`` is rejected
instead of being transcribed as Mandarin.
"""

import logging
from dataclasses import dataclass
from typing import Any, Literal, get_args

import numpy as np
import numpy.typing as npt
import torch

from vad_transcribe_py._types import (
    TranscribedSegment,
    TranscriberBase,
)
from vad_transcribe_py._utils import (
    TARGET_SAMPLE_RATE,
    ChineseConversion,
)
from vad_transcribe_py.vad_processor import (
    COHERE_TRANSCRIBE_HARD_LIMIT_SECONDS,
    COHERE_TRANSCRIBE_SOFT_LIMIT_SECONDS,
)

logger = logging.getLogger(__name__)

COHERE_TRANSCRIBE_DEFAULT_MODEL = "CohereLabs/cohere-transcribe-2.0"
COHERE_TRANSCRIBE_LANGUAGES = (
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
)
TranscriptMode = Literal['verbatim', 'clean']
COHERE_TRANSCRIBE_MODES: tuple[TranscriptMode, ...] = get_args(TranscriptMode)
# Sentences longer than this (speech the model left unpunctuated) are split
# into lines at the longest pauses.
COHERE_TRANSCRIBE_MAX_LINE_SECONDS = 30.0
# Codes people use for Cantonese. The model would write Mandarin for them.
_CANTONESE_CODES = ("yue", "zh-hk", "zh-yue")
# These marks always close a sentence. The tokenizer writes the full-width
# ？ and ！ of Chinese and Japanese as ASCII, with no space after them.
_SENTENCE_END = ("?", "!", "。", "？", "！", "؟", "۔")
# These close one only before a space or the end of the text: a period, so
# "3.5" stays whole, and after a Greek word the Greek question mark, which is
# written ";" (the tokenizer turns U+037E into it).
_SPACED_SENTENCE_END = (".", ";")
_CLOSING_MARKS = "\"'”’」』）)】》"


def resolve_language(language: str | None) -> str | None:
    """Validate a language code for Cohere Transcribe. None means automatic detection."""
    if language is None:
        return None
    if language.lower() in _CANTONESE_CODES:
        raise ValueError(
            f"Cohere Transcribe does not support Cantonese ('{language}'). "
            "Use a backend that does: whisper, qwen-asr-rs, qwen-asr-mlx, or glm-asr."
        )
    if language not in COHERE_TRANSCRIBE_LANGUAGES:
        raise ValueError(
            f"Unrecognized language code '{language}' for Cohere Transcribe. "
            f"Available: {', '.join(COHERE_TRANSCRIBE_LANGUAGES)}"
        )
    return language


def _detect_device(device: str | None = None) -> str:
    """Resolve a torch device for Cohere Transcribe."""
    if device is None:
        if torch.cuda.is_available():
            return "cuda:0"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    if device == "cuda":
        return "cuda:0"
    if device == "metal":
        return "mps"
    return device


def _dtype_for_device(device: str) -> torch.dtype:
    """The weights ship in bf16: kept on CUDA, fp16 on MPS, fp32 on CPU."""
    if device.startswith("cuda"):
        return torch.bfloat16
    if device == "mps":
        return torch.float16
    return torch.float32


@dataclass
class _TimedText:
    """A stretch of the transcript with the time of the word it starts with."""
    text: str
    start: float
    end: float


def timed_pieces(text: str, words: list[dict[str, Any]]) -> list[_TimedText]:
    """Cut ``text`` into one piece per timed word, keeping every character.

    ``words`` are the processor's ``{"text", "timestamp": (start, end)}`` entries.
    Punctuation and spacing are not timed, so each piece runs from its word to
    the next one and carries what follows the word. A word that cannot be found
    in the text (the processor normalizes it) is left to the piece before it.
    """
    spans: list[tuple[int, float, float]] = []
    cursor = 0
    for word in words:
        position = text.find(word["text"], cursor)
        if position < 0 or not word["text"]:
            continue
        start, end = word["timestamp"]
        spans.append((position, float(start), float(end)))
        cursor = position + len(word["text"])

    pieces: list[_TimedText] = []
    for idx, (position, start, end) in enumerate(spans):
        begin = 0 if idx == 0 else position
        stop = spans[idx + 1][0] if idx + 1 < len(spans) else len(text)
        pieces.append(_TimedText(text[begin:stop], start, end))
    return pieces


def _is_greek(char: str) -> bool:
    return "\u0370" <= char <= "\u03ff" or "\u1f00" <= char <= "\u1fff"


def _ends_sentence(piece: str, following: str | None) -> bool:
    """Whether a sentence ends with ``piece``, given the piece after it (None at the end)."""
    stripped = piece.rstrip().rstrip(_CLOSING_MARKS)
    if stripped.endswith(_SENTENCE_END):
        return True
    if not stripped.endswith(_SPACED_SENTENCE_END):
        return False
    if stripped.endswith(";") and not any(_is_greek(char) for char in stripped):
        return False
    return following is None or piece != piece.rstrip() or following[:1].isspace()


def split_sentences(pieces: list[_TimedText]) -> list[list[_TimedText]]:
    """Group pieces into sentences ending at terminal punctuation.

    Known limit: an untimed mark that opens the next sentence (「, «, a dialogue
    dash) sits at the end of the piece before it and hides that sentence's end,
    so the two sentences stay on one line.
    """
    sentences: list[list[_TimedText]] = []
    current: list[_TimedText] = []
    for idx, piece in enumerate(pieces):
        current.append(piece)
        following = pieces[idx + 1].text if idx + 1 < len(pieces) else None
        if _ends_sentence(piece.text, following):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


def split_long_line(pieces: list[_TimedText], max_seconds: float) -> list[list[_TimedText]]:
    """Split a line longer than ``max_seconds`` at its longest pause, recursively.

    The split goes before a word in the middle half of the line (anywhere if the
    middle half has none); ties go to the word nearest the middle.
    """
    if len(pieces) < 2 or pieces[-1].end - pieces[0].start <= max_seconds:
        return [pieces]
    first, last = pieces[0].start, pieces[-1].end
    quarter = (last - first) / 4
    candidates = range(1, len(pieces))
    middle = [i for i in candidates if first + quarter <= pieces[i].start <= last - quarter]
    center = (first + last) / 2
    best = max(
        middle or candidates,
        key=lambda i: (pieces[i].start - pieces[i - 1].end, -abs(pieces[i].start - center)),
    )
    return split_long_line(pieces[:best], max_seconds) + split_long_line(pieces[best:], max_seconds)


class CohereTranscribeBackend(TranscriberBase):
    """Transcriber backend using Cohere Transcribe 2 via Transformers."""

    def __init__(
        self,
        language: str | None,
        model: str = COHERE_TRANSCRIBE_DEFAULT_MODEL,
        chinese_conversion: ChineseConversion = 'none',
        num_threads: int | None = None,
        device: str | None = None,
        sub_timestamps: bool = True,
        transcript_mode: TranscriptMode = 'verbatim',
    ):
        # Fail on an unsupported language before downloading or loading the model.
        super().__init__(resolve_language(language), chinese_conversion, num_threads)
        if transcript_mode not in COHERE_TRANSCRIBE_MODES:
            raise ValueError(
                f"Unsupported transcript mode '{transcript_mode}'. "
                f"Available: {', '.join(COHERE_TRANSCRIBE_MODES)}"
            )
        self.model = model
        self._device = _detect_device(device)
        self._sub_timestamps = sub_timestamps
        self._transcript_mode: TranscriptMode = transcript_mode
        self._processor: Any = None
        self._model: Any = None

        if num_threads is not None:
            torch.set_num_threads(num_threads)

        logger.info("Loading %s model via Transformers on %s...", self.model, self._device)
        self._load_model()

    @property
    def hard_limit_seconds(self) -> int:
        return COHERE_TRANSCRIBE_HARD_LIMIT_SECONDS

    @property
    def soft_limit_seconds(self) -> float | None:
        return COHERE_TRANSCRIBE_SOFT_LIMIT_SECONDS

    def _load_model(self) -> None:
        """Load Cohere Transcribe via HuggingFace Transformers."""
        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        except ImportError:
            raise ImportError(
                "transformers with Cohere Transcribe support is not installed. "
                "Install with: uv add 'transformers>=5.27.0'"
            )

        self._processor = AutoProcessor.from_pretrained(self.model)
        self._model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model,
            dtype=_dtype_for_device(self._device),
        )
        self._model.to(self._device)
        self._model.eval()
        logger.info("Cohere Transcribe model loaded: %s on %s", self.model, self._device)

    def _decode(self, audio: npt.NDArray[np.float32]) -> tuple[str, list[dict[str, Any]]]:
        """Transcribe one VAD segment into its text and, with sub-timestamps, its timed words.

        VAD segments fit in one pass (30s). The processor splits longer audio
        at quiet points and joins the chunks' text and word times back together.
        """
        inputs = self._processor.apply_transcription_request(
            audio.copy(),
            language=self.language,
            transcript_mode=self._transcript_mode,
        )
        chunk_index = inputs["audio_chunk_index"]
        inputs = inputs.to(self._model.device, dtype=self._model.dtype)

        with torch.inference_mode():
            outputs = self._model.generate(**inputs, return_alignment_logits=self._sub_timestamps)

        if not self._sub_timestamps:
            text = self._processor.decode(outputs, skip_special_tokens=True, audio_chunk_index=chunk_index)[0]
            return text.strip(), []

        transcripts = self._processor.decode(outputs.sequences, skip_special_tokens=True)
        timed = self._processor.align_word_timestamps(
            transcripts,
            outputs.alignment_logits,
            inputs["attention_mask"],
            language=self.language,
            audio_chunk_index=chunk_index,
        )[0]
        if timed["alignment_error"]:
            logger.debug("Cohere Transcribe word timing: %s", timed["alignment_error"])
        return timed["text"].strip(), timed["chunks"]

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        start_offset: float = 0.0,
    ) -> list[TranscribedSegment]:
        """Transcribe one VAD segment; split into sentences when sub_timestamps is on."""
        assert self._processor is not None
        assert self._model is not None

        text, words = self._decode(audio)
        if not text:
            return []
        duration = len(audio) / TARGET_SAMPLE_RATE
        end_time = start_offset + duration
        pieces = timed_pieces(text, words)
        if not pieces:
            # Sub-timestamps are off, or no word could be timed.
            return [self._make_segment(text, start_offset, end_time)]

        segments: list[TranscribedSegment] = []
        lines = [
            line
            for sentence in split_sentences(pieces)
            for line in split_long_line(sentence, COHERE_TRANSCRIBE_MAX_LINE_SECONDS)
        ]
        for line in lines:
            line_text = "".join(piece.text for piece in line).strip()
            if not line_text:
                continue
            start = min(line[0].start, duration)
            end = min(max(line[-1].end, start), duration)
            segments.append(self._make_segment(line_text, start_offset + start, start_offset + end))
        return segments
