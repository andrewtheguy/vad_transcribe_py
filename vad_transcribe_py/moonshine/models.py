"""Model registry and constants for Moonshine ONNX models.

Trimmed to English, Chinese and Spanish. Chinese and Spanish have streaming
models only: upstream deprecated their non-streaming ones.
"""

from enum import IntEnum
from typing import TypedDict

from vad_transcribe_py._languages import UnsupportedLanguageError
from vad_transcribe_py.vad_processor import (
    MOONSHINE_NON_STREAMING_HARD_LIMIT_SECONDS,
    MOONSHINE_NON_STREAMING_SOFT_LIMIT_SECONDS,
    MOONSHINE_STREAMING_HARD_LIMIT_SECONDS,
    MOONSHINE_STREAMING_SOFT_LIMIT_SECONDS,
    TARGET_SAMPLE_RATE,
)

SAMPLE_RATE = TARGET_SAMPLE_RATE
DEFAULT_LANGUAGE = "en"
DEFAULT_MODEL = "small-streaming"


class ModelArch(IntEnum):
    TINY = 0
    BASE = 1
    TINY_STREAMING = 2
    BASE_STREAMING = 3
    SMALL_STREAMING = 4
    MEDIUM_STREAMING = 5


STREAMING_ARCHS = {
    ModelArch.TINY_STREAMING,
    ModelArch.BASE_STREAMING,
    ModelArch.SMALL_STREAMING,
    ModelArch.MEDIUM_STREAMING,
}


class _ModelEntry(TypedDict):
    model_name: str
    model_arch: ModelArch
    download_url: str
    hard_max_speech_seconds: int
    soft_max_speech_seconds: float


class _LanguageInfo(TypedDict):
    english_name: str
    models: list[_ModelEntry]


def _moonshine_model(
    model_name: str,
    model_arch: ModelArch,
    download_url: str,
) -> _ModelEntry:
    is_streaming = model_arch in STREAMING_ARCHS
    return {
        "model_name": model_name,
        "model_arch": model_arch,
        "download_url": download_url,
        "hard_max_speech_seconds": MOONSHINE_STREAMING_HARD_LIMIT_SECONDS if is_streaming else MOONSHINE_NON_STREAMING_HARD_LIMIT_SECONDS,
        "soft_max_speech_seconds": MOONSHINE_STREAMING_SOFT_LIMIT_SECONDS if is_streaming else MOONSHINE_NON_STREAMING_SOFT_LIMIT_SECONDS,
    }

# Streaming weights live in dated directories: upstream publishes re-quantized
# weights in a new directory instead of overwriting, so each language moves on
# its own. The model cache is keyed by URL, so a new directory is a new download.
# Upstream list:
# https://github.com/moonshine-ai/moonshine/blob/main/core/moonshine-model-catalog.cpp
_CDN = "https://download.moonshine.ai/model"
_EN_STREAMING_DIR = "quantized_26_11_02"
_ZH_STREAMING_DIR = "quantized_26_08_24"
_ES_STREAMING_DIR = "quantized_26_08_24"

# The first model of a language is its default, except English (DEFAULT_MODEL).
MODEL_INFO: dict[str, _LanguageInfo] = {
    "en": {
        "english_name": "English",
        "models": [
            _moonshine_model(
                "medium-streaming-en",
                ModelArch.MEDIUM_STREAMING,
                f"{_CDN}/medium-streaming-en/{_EN_STREAMING_DIR}",
            ),
            _moonshine_model(
                "small-streaming-en",
                ModelArch.SMALL_STREAMING,
                f"{_CDN}/small-streaming-en/{_EN_STREAMING_DIR}",
            ),
            _moonshine_model(
                "base-en",
                ModelArch.BASE,
                f"{_CDN}/base-en/quantized/base-en",
            ),
            _moonshine_model(
                "tiny-streaming-en",
                ModelArch.TINY_STREAMING,
                f"{_CDN}/tiny-streaming-en/{_EN_STREAMING_DIR}",
            ),
            _moonshine_model(
                "tiny-en",
                ModelArch.TINY,
                f"{_CDN}/tiny-en/quantized/tiny-en",
            ),
        ],
    },
    "zh": {
        "english_name": "Chinese",
        "models": [
            _moonshine_model(
                "tiny-streaming-zh",
                ModelArch.TINY_STREAMING,
                f"{_CDN}/tiny-streaming-zh/{_ZH_STREAMING_DIR}",
            ),
        ],
    },
    "es": {
        "english_name": "Spanish",
        "models": [
            _moonshine_model(
                "small-streaming-es",
                ModelArch.SMALL_STREAMING,
                f"{_CDN}/small-streaming-es/{_ES_STREAMING_DIR}",
            ),
            _moonshine_model(
                "tiny-streaming-es",
                ModelArch.TINY_STREAMING,
                f"{_CDN}/tiny-streaming-es/{_ES_STREAMING_DIR}",
            ),
        ],
    },
}

LANGUAGE_NAMES = tuple(MODEL_INFO.keys())


def _scoped_model_name(language: str, model_name: str) -> str:
    suffix = f"-{language}"
    if model_name.endswith(suffix):
        return model_name[: -len(suffix)]
    return model_name


MODEL_NAMES_BY_LANGUAGE = {
    language: tuple(
        _scoped_model_name(language, model["model_name"])
        for model in info["models"]
    )
    for language, info in MODEL_INFO.items()
}


def default_model_for_language(language: str) -> str:
    """Return the default CLI model name for a language."""
    if language == DEFAULT_LANGUAGE:
        return DEFAULT_MODEL
    return MODEL_NAMES_BY_LANGUAGE[language][0]


def resolve_model(
    language: str = DEFAULT_LANGUAGE, model: str | None = None
) -> tuple[str, str, ModelArch, bool, str, int, float | None]:
    """Resolve a language + scoped model name to model runtime settings.

    Returns:
        (model_name, language, model_arch, is_streaming, download_url,
         hard_max_speech_seconds, soft_max_speech_seconds)
    """
    if language.lower() not in MODEL_INFO:
        raise UnsupportedLanguageError(language, LANGUAGE_NAMES, 'moonshine')
    language = language.lower()

    if model is None:
        model = default_model_for_language(language)
    model = model.lower()

    for model_info in MODEL_INFO[language]["models"]:
        if _scoped_model_name(language, model_info["model_name"]) != model:
            continue
        arch = model_info["model_arch"]
        is_streaming = arch in STREAMING_ARCHS
        return (
            model_info["model_name"],
            language,
            arch,
            is_streaming,
            model_info["download_url"],
            model_info["hard_max_speech_seconds"],
            model_info["soft_max_speech_seconds"],
        )

    available = ", ".join(MODEL_NAMES_BY_LANGUAGE[language])
    raise ValueError(
        f"Unknown model for language {language}: {model}. Available: {available}"
    )
