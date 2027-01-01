"""Every backend rejects an unsupported --language the same way, before loading a model."""

import sys
from types import ModuleType, SimpleNamespace

import pytest

from vad_transcribe_py import cli
from vad_transcribe_py._languages import UnsupportedLanguageError, resolve_language
from vad_transcribe_py.audio_transcriber import create_transcriber
from vad_transcribe_py.backends.whisper import _resolve_whisper_language

WHISPER_LARGE_V3 = SimpleNamespace(is_multilingual=True, lang_to_id={"<|en|>": 1, "<|zh|>": 2, "<|yue|>": 3})
WHISPER_SMALL = SimpleNamespace(is_multilingual=True, lang_to_id={"<|en|>": 1, "<|zh|>": 2})
WHISPER_ENGLISH_ONLY = SimpleNamespace(is_multilingual=False)
NEMOTRON_PROMPTS = {"en": 0, "zh-CN": 4, "auto": 101}


@pytest.fixture(autouse=True)
def no_model_loading(monkeypatch):
    """Serve only the small config files; loading any weights fails the test."""
    def fail(*_args, **_kwargs):
        raise AssertionError("model must not load for an unsupported language")

    import transformers

    for name in ("AutoModelForSpeechSeq2Seq", "AutoModelForRNNT"):
        monkeypatch.setattr(getattr(transformers, name), "from_pretrained", fail)
    monkeypatch.setattr(transformers.GenerationConfig, "from_pretrained", lambda _model: WHISPER_SMALL)
    monkeypatch.setattr(
        transformers.AutoProcessor, "from_pretrained",
        lambda _model: SimpleNamespace(prompt_dictionary=NEMOTRON_PROMPTS),
    )
    monkeypatch.setattr("vad_transcribe_py.moonshine.download_model", fail)
    monkeypatch.setattr("vad_transcribe_py.backends.tinyasr.model_files", fail)

    mlx_utils = ModuleType("mlx_audio.stt.utils")
    mlx_utils.load_model = fail  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", ModuleType("mlx_audio"))
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", ModuleType("mlx_audio.stt"))
    monkeypatch.setitem(sys.modules, "mlx_audio.stt.utils", mlx_utils)
    qwencandle = ModuleType("qwencandle")
    qwencandle.QwenAsr = fail  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "qwencandle", qwencandle)


def test_resolve_language():
    assert resolve_language(None, ("en", "zh"), "moonshine") is None
    assert resolve_language("", ("en", "zh"), "moonshine") is None
    assert resolve_language("ZH", ("en", "zh"), "moonshine") == "zh"
    with pytest.raises(UnsupportedLanguageError) as error:
        resolve_language("xx", ("en", "zh"), "moonshine")
    assert str(error.value) == "Language 'xx' is not supported by the moonshine backend. Supported: en, zh."


@pytest.mark.parametrize("code", ["yue", "YUE", "zh-HK", "zh-yue", "cantonese"])
def test_cantonese_error_names_the_backends_that_support_it(code):
    with pytest.raises(UnsupportedLanguageError, match="For Cantonese, use --language yue with a backend .*qwen-asr-rs"):
        resolve_language(code, ("en", "zh"), "moonshine")


def test_cantonese_error_gives_the_code_when_the_backend_supports_it():
    with pytest.raises(UnsupportedLanguageError, match=r"For Cantonese, use --language yue\. Supported: zh, yue\.$"):
        resolve_language("zh-HK", ("zh", "yue"), "qwen-asr-rs")


@pytest.mark.parametrize("backend", cli.TRANSCRIBE_BACKENDS)
def test_every_backend_rejects_an_unsupported_language_before_loading(backend):
    with pytest.raises(UnsupportedLanguageError, match=f"^Language 'xx' is not supported by the {backend} backend"):
        create_transcriber("xx", backend=backend)


@pytest.mark.parametrize("backend, model", [
    ("moonshine", None), ("cohere-transcribe", None), ("nemotron-asr", None), ("whisper", "small"),
])
def test_cli_rejects_cantonese_with_one_error_line(backend, model, monkeypatch, caplog):
    monkeypatch.setattr(cli, "validate_audio_source", lambda _source: None)
    argv = ["vad-transcribe-py", "transcribe", "--file", "a.wav", "--backend", backend, "--language", "yue"]
    monkeypatch.setattr(sys, "argv", argv + (["--model", model] if model else []))

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    error = caplog.records[-1].getMessage()
    assert error.startswith(f"Error: Language 'yue' is not supported by the {backend} backend")
    assert "For Cantonese, use --language yue with a backend that supports it" in error


def test_whisper_language_depends_on_the_model():
    assert _resolve_whisper_language(None, "small", WHISPER_SMALL) is None
    assert _resolve_whisper_language("yue", "large-v3", WHISPER_LARGE_V3) == "yue"
    assert _resolve_whisper_language("Cantonese", "large-v3", WHISPER_LARGE_V3) == "yue"
    with pytest.raises(UnsupportedLanguageError, match="whisper backend with model small.*Supported: en, zh"):
        _resolve_whisper_language("yue", "small", WHISPER_SMALL)
    # This fine-tune writes Cantonese under the zh code.
    assert _resolve_whisper_language("yue", "alvanlii/whisper-small-cantonese", WHISPER_SMALL) == "zh"


def test_whisper_model_without_a_language_list_rejects_any_language():
    generation_config = SimpleNamespace(is_multilingual=True)
    # Transformers would reject the language too, but only after loading the weights.
    with pytest.raises(ValueError, match="some/model does not list its languages"):
        _resolve_whisper_language("en", "some/model", generation_config)
    assert _resolve_whisper_language(None, "some/model", generation_config) is None


def test_whisper_unreadable_config_keeps_the_original_error(monkeypatch):
    # Transformers raises OSError for a missing file, a malformed one and a wrong model name.
    def unreadable(_model):
        raise OSError("not a valid JSON file")

    monkeypatch.setattr("transformers.GenerationConfig.from_pretrained", unreadable)
    with pytest.raises(ValueError, match="generation config of Whisper model some/model: not a valid JSON file"):
        create_transcriber("en", model="some/model")


@pytest.mark.parametrize("source", [["--file", "a.wav"], ["--stdin"]])
def test_cli_checks_the_language_before_loading_the_singing_detector(source, monkeypatch, caplog):
    def fail(**_kwargs):
        raise AssertionError("singing detector must not load for an unsupported language")

    monkeypatch.setattr(cli, "validate_audio_source", lambda _source: None)
    monkeypatch.setattr("vad_transcribe_py.singing_detector.SingingDetector", fail)
    monkeypatch.setattr(sys, "argv", [
        "vad-transcribe-py", "transcribe", *source, "--backend", "moonshine", "--language", "yue", "--flag-singing",
    ])

    with pytest.raises(SystemExit) as exit_info:
        cli.main()

    assert exit_info.value.code == 1
    assert "Language 'yue' is not supported by the moonshine backend" in caplog.records[-1].getMessage()


def test_whisper_english_only_model_accepts_only_english():
    # Transformers rejects any language for these models, so "en" is dropped.
    assert _resolve_whisper_language("en", "small.en", WHISPER_ENGLISH_ONLY) is None
    with pytest.raises(UnsupportedLanguageError, match="model small.en.*Supported: en"):
        _resolve_whisper_language("yue", "small.en", WHISPER_ENGLISH_ONLY)
