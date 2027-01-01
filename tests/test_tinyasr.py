import hashlib
import sys

import numpy as np
import pytest
import tinyasr_py
from tinyasr_py import Word

import vad_transcribe_py.audio_transcriber as audio_transcriber
import vad_transcribe_py.tinyasr.download as tinyasr_download
from vad_transcribe_py import cli
from vad_transcribe_py._languages import UnsupportedLanguageError
from vad_transcribe_py.backends.tinyasr import (
    TinyASRBackend,
    join_lines,
    join_words,
    match_language,
    split_sentences,
)
from vad_transcribe_py.tinyasr import (
    TINYASR_MODEL_IDS,
    TINYASR_REVISION,
    model_files,
    resolve_model,
    supported_languages,
)
from vad_transcribe_py.tinyasr.models import TINYASR_FILES, TINYASR_VAD_FILE
from vad_transcribe_py.vad_processor import (
    DEFAULT_MIN_SILENCE_DURATION_MS,
    TINYASR_HARD_LIMIT_SECONDS,
    TINYASR_SOFT_LIMIT_SECONDS,
)

SECOND = 16000


class _FakeModel:
    """Stands in for a loaded tinyasr_py model: returns fixed pieces and records its calls."""

    def __init__(self, pieces=()):
        self.pieces = list(pieces)
        self.calls = []

    def transcribe(self, audio, language):
        self.calls.append((audio, language))
        return self.pieces


@pytest.fixture()
def stub_tinyasr(monkeypatch):
    """Stub model loading: a model has the languages of its ID, and zh its two scripts."""
    loads = []

    def load(self, model, threads):
        loads.append((model, threads))
        self._model = _FakeModel()
        return ["zh-Hans", "zh-Hant"] if model == "zh" else model.split("-")

    monkeypatch.setattr(TinyASRBackend, "_load_model", load)
    return loads


def _piece(*words):
    return [Word(text, start, end, join) for text, start, end, join in words]


def _git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


class _Response:
    def __init__(self, data: bytes, status: int = 200):
        self.data, self.status = data, status

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def raise_for_status(self):
        if self.status != 200:
            raise tinyasr_download.requests.HTTPError(f"{self.status}")

    def iter_content(self, chunk_size):
        yield from (self.data[i:i + chunk_size] for i in range(0, len(self.data), chunk_size))


@pytest.fixture()
def served(monkeypatch, tmp_path):
    """Serve one small model file, ``tiny.tzf.gz``, into an empty cache; returns the requested URLs."""
    data = b"not really a model"
    urls = []
    state = {"data": data}

    def get(url, **_kwargs):
        urls.append(url)
        return _Response(state["data"])

    monkeypatch.setenv("TINYASR_CACHE", str(tmp_path))
    monkeypatch.setitem(TINYASR_FILES, "tiny.tzf.gz", (len(data), _git_blob_sha1(data)))
    monkeypatch.setattr(tinyasr_download.requests, "get", get)
    return urls, state


def test_model_list_is_for_the_commit_the_library_was_built_from():
    # A model file is only sure to load in its own version of the library.
    assert TINYASR_REVISION == tinyasr_py.UPSTREAM_REVISION
    assert len(TINYASR_MODEL_IDS) == 38
    assert TINYASR_VAD_FILE in TINYASR_FILES
    assert all(f"{model_id}.tzf.gz" in TINYASR_FILES for model_id in TINYASR_MODEL_IDS)


def test_git_blob_sha1_is_the_hash_git_gives(tmp_path):
    (tmp_path / "empty").write_bytes(b"")
    (tmp_path / "hello").write_bytes(b"hello\n")
    assert tinyasr_download.git_blob_sha1(tmp_path / "empty") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
    assert tinyasr_download.git_blob_sha1(tmp_path / "hello") == "ce013625030ba8dba906f756967f9e9ca394464a"


def test_download_file_caches_a_file_that_checks_out(served, tmp_path):
    urls, _state = served
    path = tinyasr_download.download_file("tiny.tzf.gz")

    assert path == tmp_path / TINYASR_REVISION / "tiny.tzf.gz"
    assert path.read_bytes() == b"not really a model"
    assert urls == [f"https://raw.githubusercontent.com/dkaraush/tinyasr/{TINYASR_REVISION}/models/tiny.tzf.gz"]
    # The second call reads the cache.
    assert tinyasr_download.download_file("tiny.tzf.gz") == path
    assert len(urls) == 1


@pytest.mark.parametrize("data, error", [
    (b"not really a mod", "downloaded 16 bytes, expected 18"),
    (b"not really a MODEL", "downloaded file has git hash"),
])
def test_download_file_refuses_a_file_that_does_not_check_out(served, tmp_path, data, error):
    _urls, state = served
    state["data"] = data
    with pytest.raises(OSError, match=error):
        tinyasr_download.download_file("tiny.tzf.gz")
    assert [p.name for p in (tmp_path / TINYASR_REVISION).iterdir() if p.suffix != ".lock"] == []


def test_model_files_takes_a_model_id_or_a_local_file(monkeypatch, tmp_path):
    monkeypatch.setattr(tinyasr_download, "download_file", lambda name: tmp_path / "cache" / name)
    assert model_files("en-ru-uk") == (tmp_path / "cache" / "en-ru-uk.tzf.gz", tmp_path / "cache" / TINYASR_VAD_FILE)

    local = tmp_path / "custom.tzf"
    local.write_bytes(b"x")
    assert model_files(str(local)) == (local, tmp_path / "cache" / TINYASR_VAD_FILE)

    with pytest.raises(ValueError, match="Unknown tinyasr model 'nope': not a model ID and not a file"):
        model_files("nope")


def test_resolve_model_picks_the_model_that_has_the_language():
    assert resolve_model("yue") == "yue"
    assert resolve_model("ZH") == "zh"
    assert resolve_model("zh-Hant") == "zh"
    assert resolve_model("es") == "en-es-it-pt"
    assert resolve_model("uk") == "en-ru-uk"


def test_resolve_model_for_a_language_in_several_models():
    # English is in four models; upstream's published English scores are en-ru-uk's.
    assert resolve_model("en") == "en-ru-uk"
    # Otherwise the model with the fewest languages: the language's own.
    assert resolve_model("fa") == "fa"
    assert resolve_model("bn") == "bn"


def test_resolve_model_keeps_a_model_given_by_the_user():
    assert resolve_model("en", "en-es-it-pt") == "en-es-it-pt"
    assert resolve_model("zh-Hant", "zh") == "zh"
    # A local file's languages are only known once it is loaded.
    assert resolve_model("nn", "./custom.tzf") == "./custom.tzf"


def test_resolve_model_rejects_a_model_id_without_the_language():
    with pytest.raises(
        UnsupportedLanguageError,
        match=r"^Language 'ru' is not supported by the tinyasr backend with model en-es-it-pt\. Supported: en, es, it, pt\.$",
    ):
        resolve_model("ru", "en-es-it-pt")


@pytest.mark.parametrize("language", ["zh-HK", "zh-yue", "Cantonese"])
def test_resolve_model_rejects_a_name_for_cantonese_that_is_not_its_code(language):
    # "zh-HK" reads as a variant of Chinese, and would otherwise pick the Mandarin model.
    with pytest.raises(UnsupportedLanguageError, match=r"tinyasr backend\. For Cantonese, use --language yue\. Supported: "):
        resolve_model(language)
    with pytest.raises(UnsupportedLanguageError, match=r"with model zh\. For Cantonese, use --language yue with"):
        resolve_model(language, "zh")
    with pytest.raises(UnsupportedLanguageError, match=r"with model yue\. For Cantonese, use --language yue\."):
        resolve_model(language, "yue")


def test_tinyasr_rejects_a_name_for_cantonese_before_loading(stub_tinyasr):
    with pytest.raises(UnsupportedLanguageError, match="For Cantonese, use --language yue"):
        TinyASRBackend(language="zh-HK")
    assert stub_tinyasr == []
    assert TinyASRBackend(language="yue").model == "yue"


def test_tinyasr_rejects_a_model_id_without_the_language_before_loading(stub_tinyasr):
    with pytest.raises(UnsupportedLanguageError, match="with model en-es-it-pt"):
        TinyASRBackend(language="ru", model="en-es-it-pt")
    assert stub_tinyasr == []


def test_resolve_model_rejects_a_language_no_model_has():
    with pytest.raises(UnsupportedLanguageError, match="^Language 'xx' is not supported by the tinyasr backend"):
        resolve_model("xx")
    with pytest.raises(UnsupportedLanguageError, match=r"For Cantonese, use --language yue\. Supported: "):
        resolve_model("cantonese")


def test_supported_languages_come_from_the_model_ids():
    languages = supported_languages()
    assert {"en", "zh", "yue", "es", "uz"} <= set(languages)
    assert languages == sorted(set(languages))
    assert "en-ru-uk" in TINYASR_MODEL_IDS


def test_match_language_takes_the_models_own_code():
    assert match_language("EN", ("en", "ru", "uk"), "en-ru-uk") == "en"
    assert match_language("zh-hant", ("zh-Hans", "zh-Hant"), "zh") == "zh-Hant"
    # A plain language with variants takes the first one.
    assert match_language("zh", ("zh-Hans", "zh-Hant"), "zh") == "zh-Hans"
    assert match_language("uz", ("uz-Latn", "uz-Cyrl"), "uz") == "uz-Latn"


def test_match_language_uses_the_traditional_variant_when_converting_to_traditional():
    codes = ("zh-Hans", "zh-Hant")
    assert match_language("zh", codes, "zh", "traditional") == "zh-Hant"
    assert match_language("zh", codes, "zh", "simplified") == "zh-Hans"
    # An exact code wins over the conversion.
    assert match_language("zh-Hans", codes, "zh", "traditional") == "zh-Hans"


def test_match_language_rejects_a_language_the_model_lacks():
    with pytest.raises(UnsupportedLanguageError, match="tinyasr backend with model en-ru-uk. Supported: en, ru, uk"):
        match_language("fr", ("en", "ru", "uk"), "en-ru-uk")


def test_unsupported_language_fails_before_the_model_loads(monkeypatch):
    def fail(_self, _model, _threads):
        raise AssertionError("model must not load for an unsupported language")

    monkeypatch.setattr(TinyASRBackend, "_load_model", fail)
    monkeypatch.setattr("vad_transcribe_py.backends.tinyasr.model_files", fail)
    with pytest.raises(ValueError, match="'xx' is not supported by the tinyasr backend"):
        audio_transcriber.create_transcriber("xx", backend="tinyasr")


def test_tinyasr_defaults(stub_tinyasr):
    backend = TinyASRBackend(language="en")
    assert backend.model == "en-ru-uk"
    assert backend.language == "en"
    assert stub_tinyasr == [("en-ru-uk", 1)]
    assert backend.hard_limit_seconds == TINYASR_HARD_LIMIT_SECONDS
    assert backend.soft_limit_seconds == TINYASR_SOFT_LIMIT_SECONDS
    assert backend.min_silence_duration_ms == DEFAULT_MIN_SILENCE_DURATION_MS
    # tinyasr decodes at most 20s in one pass and cuts longer audio itself.
    assert TINYASR_HARD_LIMIT_SECONDS <= 20


def test_create_transcriber_tinyasr(stub_tinyasr):
    transcriber = audio_transcriber.create_transcriber(
        "zh", backend="tinyasr", chinese_conversion="traditional", num_threads=4, sub_timestamps=False,
    )
    assert isinstance(transcriber, TinyASRBackend)
    assert transcriber.model == "zh"
    assert transcriber.language == "zh-Hant"
    assert stub_tinyasr == [("zh", 4)]


def test_create_transcriber_tinyasr_with_a_model(stub_tinyasr):
    transcriber = audio_transcriber.create_transcriber("en", model="en-es-it-pt", backend="tinyasr")
    assert isinstance(transcriber, TinyASRBackend)
    assert transcriber.model == "en-es-it-pt"
    with pytest.raises(UnsupportedLanguageError, match="with model en-es-it-pt"):
        audio_transcriber.create_transcriber("ru", model="en-es-it-pt", backend="tinyasr")


def test_create_transcriber_tinyasr_rejects_what_it_cannot_do(stub_tinyasr):
    with pytest.raises(ValueError, match="--language is required for the tinyasr backend"):
        audio_transcriber.create_transcriber(None, backend="tinyasr")
    with pytest.raises(ValueError, match="condition=True is not supported by the tinyasr backend"):
        audio_transcriber.create_transcriber("en", backend="tinyasr", condition=True)
    with pytest.raises(ValueError, match="device is not supported by the tinyasr backend"):
        audio_transcriber.create_transcriber("en", backend="tinyasr", device="cuda")
    assert stub_tinyasr == []


def test_tinyasr_rejects_a_thread_count_below_one(stub_tinyasr):
    with pytest.raises(ValueError, match="needs at least 1 thread"):
        TinyASRBackend(language="en", num_threads=0)
    assert stub_tinyasr == []


def test_cli_rejects_device_for_tinyasr(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [
        "vad-transcribe-py", "transcribe", "--file", "a.wav", "--backend", "tinyasr", "--language", "en",
        "--device", "cuda",
    ])
    with pytest.raises(SystemExit) as exit_info:
        cli.main()
    assert exit_info.value.code == 2
    assert "--device is not supported by the tinyasr backend" in capsys.readouterr().err


def test_join_words_puts_a_space_before_words_that_do_not_join():
    words = [Word("Ask", 0.0, 0.2, False), Word("not", 0.3, 0.4, False), Word("what.", 0.5, 0.6, False)]
    assert join_words(words) == "Ask not what."
    chinese = [Word("你", 0.0, 0.1, False), Word("好，", 0.1, 0.2, True), Word("AI", 0.3, 0.4, False)]
    assert join_words(chinese) == "你好， AI"


def test_join_lines_leaves_no_space_next_to_cjk():
    assert join_lines(["And so.", "Ask not."]) == "And so. Ask not."
    assert join_lines(["你好。", "再見。"]) == "你好。再見。"
    assert join_lines(["OK。", "好"]) == "OK。好"
    assert join_lines(["好", "OK"]) == "好OK"
    assert join_lines(["こんにちは。", "元気です。"]) == "こんにちは。元気です。"
    # Korean is written with spaces.
    assert join_lines(["안녕하세요.", "반갑습니다."]) == "안녕하세요. 반갑습니다."
    assert join_lines(["", "Hello.", ""]) == "Hello."


def test_split_sentences_ends_a_line_at_terminal_punctuation():
    words = [
        Word("Hi.", 0.0, 0.2, False), Word("Is", 0.5, 0.6, False), Word("it?\"", 0.6, 0.8, False),
        Word("3.5", 1.0, 1.2, False), Word("left", 1.2, 1.4, False),
    ]
    assert [join_words(sentence) for sentence in split_sentences(words)] == ["Hi.", "Is it?\"", "3.5 left"]
    chinese = [Word("好", 0.0, 0.1, False), Word("嗎？", 0.1, 0.2, True), Word("好。", 0.3, 0.4, True)]
    assert [join_words(sentence) for sentence in split_sentences(chinese)] == ["好嗎？", "好。"]
    assert split_sentences([]) == []


@pytest.mark.parametrize("first, second", [
    ("ទៅ។", "ទៅ"),       # Khmer
    ("ပါ။", "ပါ"),       # Burmese
    ("ነው።", "ነው"),     # Amharic
    ("конец.»", "да"),   # a closing guillemet after the period
    ("Well…", "maybe"),  # tinyasr itself ends a sentence at an ellipsis
])
def test_split_sentences_knows_other_scripts_sentence_ends(first, second):
    words = [Word(first, 0.0, 0.5, False), Word(second, 1.0, 1.5, False)]
    assert [[word.text for word in sentence] for sentence in split_sentences(words)] == [[first], [second]]


def test_transcribe_returns_one_segment_per_sentence(stub_tinyasr):
    backend = TinyASRBackend(language="en")
    backend._model = _FakeModel([
        _piece(("And", 0.44, 0.48, False), ("so.", 0.76, 2.2, False)),
        _piece(("Ask", 3.56, 3.8, False), ("not.", 4.12, 7.52, False), ("Ask", 8.36, 8.56, False),
               ("what.", 8.72, 10.52, False)),
    ])
    audio = np.linspace(-1.0, 1.0, 11 * SECOND, dtype=np.float32)

    segments = backend.transcribe(audio, start_offset=100.0)

    assert [(s.text, s.start, s.end) for s in segments] == [
        ("And so.", pytest.approx(100.44), pytest.approx(102.2)),
        ("Ask not.", pytest.approx(103.56), pytest.approx(107.52)),
        ("Ask what.", pytest.approx(108.36), pytest.approx(110.52)),
    ]
    # The segment goes in whole, as float32, in the one language.
    (sent, language), = backend._model.calls
    assert language == "en"
    assert sent.dtype == np.float32 and np.array_equal(sent, audio)


def test_transcribe_accepts_float64_audio(stub_tinyasr):
    backend = TinyASRBackend(language="en")
    backend._model = _FakeModel()
    audio = np.array([0.0, 0.5, -0.5], dtype=np.float64)

    assert backend.transcribe(audio) == []
    sent = backend._model.calls[0][0]
    assert sent.dtype == np.float32 and sent.flags.c_contiguous
    assert np.array_equal(sent, audio.astype(np.float32))


def test_transcribe_without_sub_timestamps_returns_the_whole_segment(stub_tinyasr):
    backend = TinyASRBackend(language="zh", chinese_conversion="traditional", sub_timestamps=False)
    backend._model = _FakeModel([
        _piece(("你", 0.2, 0.3, False), ("好。", 0.3, 0.5, True)),
        _piece(("再", 1.0, 1.1, False), ("见。", 1.1, 1.4, True)),
    ])

    segments = backend.transcribe(np.zeros(2 * SECOND, dtype=np.float32), start_offset=10.0)

    # Pieces join without a space in Chinese; the text goes through the Chinese conversion.
    assert [(s.text, s.start, s.end) for s in segments] == [("你好。再見。", 10.0, 12.0)]
    assert backend._model.calls[0][1] == "zh-Hant"


def test_transcribe_keeps_times_inside_the_segment(stub_tinyasr):
    backend = TinyASRBackend(language="en")
    backend._model = _FakeModel([_piece(("Late.", 0.9, 1.3, False)), _piece(("Later.", 1.2, 1.5, False))])

    segments = backend.transcribe(np.zeros(SECOND, dtype=np.float32), start_offset=5.0)

    assert [(s.start, s.end) for s in segments] == [(pytest.approx(5.9), 6.0), (6.0, 6.0)]


def test_transcribe_returns_nothing_without_speech(stub_tinyasr):
    backend = TinyASRBackend(language="en")
    backend._model = _FakeModel([_piece()])
    assert backend.transcribe(np.zeros(SECOND, dtype=np.float32)) == []
