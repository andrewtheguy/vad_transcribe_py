"""Model registry and constants for Moonshine ONNX models.

Trimmed to the streaming models for English, Chinese and Spanish. The older
non-streaming models (upstream's `tiny` and `base`) are not supported.
"""

from typing import TypedDict

from vad_transcribe_py._languages import UnsupportedLanguageError
from vad_transcribe_py.vad_processor import TARGET_SAMPLE_RATE

SAMPLE_RATE = TARGET_SAMPLE_RATE
DEFAULT_LANGUAGE = "en"
DEFAULT_MODEL = "small-streaming"


class _ModelEntry(TypedDict):
    model_name: str
    download_url: str


class _LanguageInfo(TypedDict):
    english_name: str
    models: list[_ModelEntry]


# The weights live in dated directories: upstream publishes re-quantized
# weights in a new directory instead of overwriting, so each language moves on
# its own. The model cache is keyed by URL, so a new directory is a new download.
# Upstream list:
# https://github.com/moonshine-ai/moonshine/blob/main/core/moonshine-model-catalog.cpp
_CDN = "https://download.moonshine.ai/model"
_EN_STREAMING_DIR = "quantized_26_11_02"
_ZH_STREAMING_DIR = "quantized_26_08_24"
_ES_STREAMING_DIR = "quantized_26_08_24"


def _moonshine_model(model_name: str, weights_dir: str) -> _ModelEntry:
    return {
        "model_name": model_name,
        "download_url": f"{_CDN}/{model_name}/{weights_dir}",
    }


# The first model of a language is its default, except English (DEFAULT_MODEL).
MODEL_INFO: dict[str, _LanguageInfo] = {
    "en": {
        "english_name": "English",
        "models": [
            _moonshine_model("medium-streaming-en", _EN_STREAMING_DIR),
            _moonshine_model("small-streaming-en", _EN_STREAMING_DIR),
            _moonshine_model("tiny-streaming-en", _EN_STREAMING_DIR),
        ],
    },
    "zh": {
        "english_name": "Chinese",
        "models": [
            _moonshine_model("tiny-streaming-zh", _ZH_STREAMING_DIR),
        ],
    },
    "es": {
        "english_name": "Spanish",
        "models": [
            _moonshine_model("small-streaming-es", _ES_STREAMING_DIR),
            _moonshine_model("tiny-streaming-es", _ES_STREAMING_DIR),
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
) -> tuple[str, str, str]:
    """Resolve a language + scoped model name to a model.

    Returns:
        (model_name, language, download_url)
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
        return model_info["model_name"], language, model_info["download_url"]

    available = ", ".join(MODEL_NAMES_BY_LANGUAGE[language])
    raise ValueError(
        f"Unknown model for language {language}: {model}. Available: {available}"
    )
