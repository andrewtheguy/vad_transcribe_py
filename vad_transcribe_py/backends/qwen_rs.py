"""Qwen3-ASR backend using the qwencandle Rust package (PyO3 bindings)."""

import logging
import os
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt

from vad_transcribe_py._languages import resolve_language
from vad_transcribe_py._types import (
    TranscribedSegment,
    TranscriberBase,
)
from vad_transcribe_py._utils import (
    TARGET_SAMPLE_RATE,
    ChineseConversion,
    conditioning_context,
    is_near_duplicate,
)
from vad_transcribe_py.vad_processor import (
    QWEN_ASR_HARD_LIMIT_SECONDS,
    QWEN_ASR_SOFT_LIMIT_SECONDS,
)

if TYPE_CHECKING:
    from qwencandle import QwenAsr

logger = logging.getLogger(__name__)

_LANGUAGE_MAP: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}


class QwenASRRsBackend(TranscriberBase):
    """Transcriber backend using Qwen3-ASR via the qwencandle Rust library."""

    def __init__(
        self,
        language: str | None,
        model: str | None = None,
        chinese_conversion: ChineseConversion = 'none',
        num_threads: int | None = None,
        device: str | None = None,
        condition: bool = True,
    ):
        # Fail on an unsupported language before downloading or loading the model.
        super().__init__(resolve_language(language, _LANGUAGE_MAP, 'qwen-asr-rs'), chinese_conversion, num_threads)
        if num_threads is not None:
            os.environ["RAYON_NUM_THREADS"] = str(num_threads)
        self._device = device or self._detect_device()
        self._condition = condition
        self._previous_text: str = ""
        self._prior_line: str = ""
        self._model: QwenAsr | None = None

        self._load_model(model)

    @property
    def hard_limit_seconds(self) -> int:
        return QWEN_ASR_HARD_LIMIT_SECONDS

    @property
    def soft_limit_seconds(self) -> float | None:
        return QWEN_ASR_SOFT_LIMIT_SECONDS

    @staticmethod
    def _detect_device() -> str:
        """Auto-detect the best available device: cuda > metal > cpu."""
        import qwencandle

        if qwencandle.is_cuda_available():
            return "cuda"
        if qwencandle.is_metal_available():
            return "metal"
        return "cpu"

    def _load_model(self, model: str | None) -> None:
        """Load Qwen3-ASR model via the qwencandle Rust bindings."""
        try:
            from qwencandle import QwenAsr
        except ImportError as e:
            # Keep the cause: an installed wheel can also fail to load (e.g. a
            # glibc it was not built for), which "not installed" would hide.
            raise ImportError(f"qwencandle could not be imported: {e}") from e

        logger.info("Loading qwencandle model (device=%s)...", self._device)
        self._model = QwenAsr(self._device, model_id=model)
        logger.info("qwencandle model loaded on %s", self._device)

    def transcribe(self, audio: npt.NDArray[np.float32], start_offset: float = 0.0) -> list[TranscribedSegment]:
        """Transcribe audio and return a single segment."""
        assert self._model is not None
        qwen_language = _LANGUAGE_MAP[self.language] if self.language else None

        context = self._previous_text if self._condition else None
        used_prompt = context is not None and context != ""

        text = self._model.transcribe(
            audio,
            language=qwen_language,
            context=context,
        )

        prompt_retry = False
        if used_prompt and is_near_duplicate(text, self._prior_line):
            logger.info("Retrying segment without conditioning context (near-duplicate of prior)")
            text = self._model.transcribe(
                audio,
                language=qwen_language,
                context=None,
            )
            prompt_retry = True

        if self._condition:
            self._previous_text = conditioning_context(text, self._prior_line)
            self._prior_line = text.strip()

        end_time = start_offset + len(audio) / TARGET_SAMPLE_RATE
        return [self._make_segment(text, start_offset, end_time, prompt_retry=prompt_retry)]
