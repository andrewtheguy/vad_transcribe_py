"""tinyasr backend: small int4 Zipformer models that run on the CPU.

Upstream (dkaraush/tinyasr) is a Rust library with a C API and no Python
package of its own. This backend uses tinyasr_py, a thin PyO3 module over its
Rust core that takes float32 arrays and local model files; the model files are
downloaded and checked by ``vad_transcribe_py.tinyasr``.

Each model covers one language or a few related ones (38 models, ~30-38 MiB
each), and a recognition runs in exactly one language, so ``--language`` picks
the model. The model times every word, so each VAD segment is split into
sentences with their own timestamps.
"""

import logging
import unicodedata
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from tinyasr_py import Word

from vad_transcribe_py._languages import UnsupportedLanguageError
from vad_transcribe_py._types import (
    TranscribedSegment,
    TranscriberBase,
)
from vad_transcribe_py._utils import (
    TARGET_SAMPLE_RATE,
    ChineseConversion,
)
from vad_transcribe_py.tinyasr import (
    BACKEND_NAME,
    model_files,
    plain_language,
    resolve_model,
)
from vad_transcribe_py.vad_processor import (
    TINYASR_HARD_LIMIT_SECONDS,
    TINYASR_SOFT_LIMIT_SECONDS,
)

if TYPE_CHECKING:
    from tinyasr_py import Model

logger = logging.getLogger(__name__)

_SENTENCE_END = (".", "?", "!", "…", "。", "？", "！", "؟", "۔", "।", "॥", "։", "។", "။", "።")
_CLOSING_MARKS = "\"'”’»」』）)】》"


def match_language(
    language: str, codes: Sequence[str], model: str, chinese_conversion: ChineseConversion = 'none',
) -> str:
    """The loaded model's own code for ``language``.

    An exact code ("zh-Hant", "uz-Cyrl") is matched ignoring case. A plain
    language the model has variants of takes the first one, except Chinese with
    Traditional conversion on, which takes the model's Traditional variant.
    """
    for code in codes:
        if code.lower() == language.lower():
            return code
    variants = [code for code in codes if plain_language(code) == language.lower()]
    if not variants:
        raise UnsupportedLanguageError(language, codes, BACKEND_NAME, model)
    if chinese_conversion == 'traditional':
        for code in variants:
            if code.lower().endswith("-hant"):
                return code
    return variants[0]


def _is_unspaced(char: str) -> bool:
    """Whether ``char`` belongs to a script written without spaces: Chinese, Japanese and their punctuation.

    Korean is as wide but puts spaces between words, so Hangul does not count.
    """
    return unicodedata.east_asian_width(char) in ("W", "F") and not unicodedata.name(char, "").startswith("HANGUL")


def join_words(words: list[Word]) -> str:
    """The text of ``words``, with a space before each one that does not join the word before it."""
    return "".join(("" if idx == 0 or word.join else " ") + word.text for idx, word in enumerate(words))


def join_lines(lines: list[str]) -> str:
    """Join lines into one text: with a space, or with nothing where either side is Chinese or Japanese."""
    text = ""
    for line in lines:
        if text and line and not (_is_unspaced(text[-1]) or _is_unspaced(line[0])):
            text += " "
        text += line
    return text


def _ends_sentence(word: str) -> bool:
    return word.rstrip(_CLOSING_MARKS).endswith(_SENTENCE_END)


def split_sentences(words: list[Word]) -> list[list[Word]]:
    """Group words into sentences ending at terminal punctuation.

    Known limit: a word with a period of its own ("Dr.", "U.S.") ends the line too.
    """
    sentences: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        current.append(word)
        if _ends_sentence(word.text):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return sentences


class TinyASRBackend(TranscriberBase):
    """Transcriber backend using tinyasr through its Python bindings."""

    def __init__(
        self,
        language: str,
        model: str | None = None,
        chinese_conversion: ChineseConversion = 'none',
        num_threads: int | None = None,
        sub_timestamps: bool = True,
    ):
        super().__init__(language, chinese_conversion, num_threads)
        if num_threads is not None and num_threads < 1:
            raise ValueError(f"The tinyasr backend needs at least 1 thread, got {num_threads}")
        # Fail on an unsupported language before downloading or loading the model.
        self.model = resolve_model(language, model)
        self._sub_timestamps = sub_timestamps
        self._model: Model | None = None

        codes = self._load_model(self.model, num_threads or 1)
        self.language = match_language(language, codes, self.model, chinese_conversion)
        logger.info("tinyasr model loaded: %s (language %s)", self.model, self.language)

    @property
    def hard_limit_seconds(self) -> int:
        return TINYASR_HARD_LIMIT_SECONDS

    @property
    def soft_limit_seconds(self) -> float | None:
        return TINYASR_SOFT_LIMIT_SECONDS

    def _load_model(self, model: str, threads: int) -> list[str]:
        """Load the model (downloading its files on first use) and return its language codes."""
        from tinyasr_py import Model

        recognizer, vad = model_files(model)
        logger.info("Loading tinyasr model %s (%d thread(s))...", model, threads)
        self._model = Model(recognizer, vad, threads=threads)
        return self._model.languages

    def _decode(self, audio: npt.NDArray[np.float32]) -> list[list[Word]]:
        """Transcribe one VAD segment into tinyasr's pieces, each a list of timed words.

        A piece ends where tinyasr hears the speaker finish a sentence, so one
        segment can give several.
        """
        assert self._model is not None
        assert self.language is not None
        pieces = self._model.transcribe(np.ascontiguousarray(audio, dtype=np.float32), self.language)
        return [piece for piece in pieces if piece]

    def transcribe(
        self,
        audio: npt.NDArray[np.float32],
        start_offset: float = 0.0,
    ) -> list[TranscribedSegment]:
        """Transcribe one VAD segment; split into sentences when sub_timestamps is on."""
        pieces = self._decode(audio)
        sentences = [sentence for piece in pieces for sentence in split_sentences(piece)]
        if not sentences:
            return []
        duration = len(audio) / TARGET_SAMPLE_RATE
        if not self._sub_timestamps:
            text = join_lines([join_words(piece) for piece in pieces])
            return [self._make_segment(text, start_offset, start_offset + duration)]

        segments: list[TranscribedSegment] = []
        for sentence in sentences:
            start = min(sentence[0].start, duration)
            end = min(max(sentence[-1].end, start), duration)
            segments.append(self._make_segment(join_words(sentence), start_offset + start, start_offset + end))
        return segments
