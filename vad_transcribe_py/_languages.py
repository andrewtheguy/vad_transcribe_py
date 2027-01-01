"""Shared --language validation, so every backend rejects a language the same way."""

from collections.abc import Collection

# What people pass for Cantonese. Only "yue" is a code the backends accept.
_CANTONESE_NAMES = ("yue", "zh-hk", "zh-yue", "cantonese")
_CANTONESE_BACKENDS = "whisper (large-v3 or large-v3-turbo), qwen-asr-rs, qwen-asr-mlx, or tinyasr"


class UnsupportedLanguageError(ValueError):
    """The selected backend or model does not support the requested language."""

    def __init__(self, language: str, supported: Collection[str], backend: str, model: str | None = None):
        target = f"the {backend} backend"
        if model is not None:
            target += f" with model {model}"
        message = f"Language '{language}' is not supported by {target}."
        if language.lower() in _CANTONESE_NAMES:
            if "yue" in supported:
                message += " For Cantonese, use --language yue."
            else:
                message += f" For Cantonese, use --language yue with a backend that supports it: {_CANTONESE_BACKENDS}."
        super().__init__(f"{message} Supported: {', '.join(supported)}.")


def is_cantonese_alias(language: str) -> bool:
    """Whether *language* is a name for Cantonese other than its code, "yue"."""
    return language.lower() in _CANTONESE_NAMES and language.lower() != "yue"


def resolve_language(
    language: str | None, supported: Collection[str], backend: str, model: str | None = None,
) -> str | None:
    """Return the supported code matching *language*, ignoring case.

    An omitted or empty language returns None (automatic detection). Pass *model*
    when the supported languages depend on the model and not only on the backend.
    """
    if not language:
        return None
    for code in supported:
        if code.lower() == language.lower():
            return code
    raise UnsupportedLanguageError(language, supported, backend, model)
