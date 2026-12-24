from types import SimpleNamespace

import numpy as np
import pytest
import torch

import vad_transcribe_py.audio_transcriber as audio_transcriber
from vad_transcribe_py.backends.cohere_transcribe import (
    COHERE_TRANSCRIBE_DEFAULT_MODEL,
    COHERE_TRANSCRIBE_LANGUAGES,
    CohereTranscribeBackend,
    resolve_language,
    split_long_line,
    split_sentences,
    timed_pieces,
)
from vad_transcribe_py.vad_processor import (
    COHERE_TRANSCRIBE_HARD_LIMIT_SECONDS,
    COHERE_TRANSCRIBE_SOFT_LIMIT_SECONDS,
    DEFAULT_MIN_SILENCE_DURATION_MS,
)


def _words(*entries: tuple[str, float, float]) -> list[dict]:
    return [{"text": text, "timestamp": (start, end)} for text, start, end in entries]


@pytest.fixture()
def stub_cohere(monkeypatch):
    """Stub out CohereTranscribeBackend model loading and device detection."""
    monkeypatch.setattr(CohereTranscribeBackend, "_load_model", lambda _self: None)
    monkeypatch.setattr(
        "vad_transcribe_py.backends.cohere_transcribe._detect_device", lambda _device=None: "cpu"
    )


def test_resolve_language():
    assert resolve_language(None) is None
    for code in COHERE_TRANSCRIBE_LANGUAGES:
        assert resolve_language(code) == code
    with pytest.raises(ValueError, match="Unrecognized language code 'ru'"):
        resolve_language("ru")


@pytest.mark.parametrize("code", ["yue", "YUE", "zh-HK", "zh-yue"])
def test_resolve_language_rejects_cantonese(code):
    with pytest.raises(ValueError, match="does not support Cantonese"):
        resolve_language(code)


def test_cantonese_fails_before_the_model_loads(monkeypatch):
    def fail(_self):
        raise AssertionError("model must not load for an unsupported language")

    monkeypatch.setattr(CohereTranscribeBackend, "_load_model", fail)
    with pytest.raises(ValueError, match="does not support Cantonese"):
        audio_transcriber.create_transcriber("yue", backend="cohere-transcribe")


def test_cohere_defaults(stub_cohere):
    backend = CohereTranscribeBackend(language="en")
    assert backend.model == COHERE_TRANSCRIBE_DEFAULT_MODEL
    assert backend.hard_limit_seconds == COHERE_TRANSCRIBE_HARD_LIMIT_SECONDS
    assert backend.soft_limit_seconds == COHERE_TRANSCRIBE_SOFT_LIMIT_SECONDS
    assert backend.min_silence_duration_ms == DEFAULT_MIN_SILENCE_DURATION_MS
    # Longer audio is split by the processor at a point that can fall mid-sentence.
    assert COHERE_TRANSCRIBE_HARD_LIMIT_SECONDS <= 30


def test_create_transcriber_cohere(stub_cohere):
    transcriber = audio_transcriber.create_transcriber(
        "zh", backend="cohere-transcribe", chinese_conversion="traditional", sub_timestamps=False,
        transcript_mode="clean",
    )
    assert isinstance(transcriber, CohereTranscribeBackend)
    assert transcriber.model == COHERE_TRANSCRIBE_DEFAULT_MODEL
    assert transcriber.language == "zh"
    assert transcriber.chinese_conversion == "traditional"
    assert transcriber._sub_timestamps is False
    assert transcriber._transcript_mode == "clean"


def test_create_transcriber_cohere_model_override(stub_cohere):
    transcriber = audio_transcriber.create_transcriber(
        None, model="CohereLabs/cohere-transcribe-2.0-nano", backend="cohere-transcribe"
    )
    assert isinstance(transcriber, CohereTranscribeBackend)
    assert transcriber.model == "CohereLabs/cohere-transcribe-2.0-nano"
    assert transcriber._transcript_mode == "verbatim"


def test_create_transcriber_cohere_rejects_condition(stub_cohere):
    with pytest.raises(ValueError, match="condition=True is not supported"):
        audio_transcriber.create_transcriber("en", backend="cohere-transcribe", condition=True)


def test_create_transcriber_cohere_rejects_unknown_transcript_mode(stub_cohere):
    with pytest.raises(ValueError, match="Unsupported transcript mode 'tidy'"):
        audio_transcriber.create_transcriber("en", backend="cohere-transcribe", transcript_mode="tidy")


def test_transcript_mode_is_cohere_only():
    with pytest.raises(ValueError, match="transcript_mode is not supported by the glm-asr backend"):
        audio_transcriber.create_transcriber("en", backend="glm-asr", transcript_mode="clean")


def test_timed_pieces_keep_every_character():
    text = "Hi there. It costs 3.5, right?"
    words = _words(
        ("Hi", 0.1, 0.3), ("there.", 0.3, 0.8), ("It", 1.5, 1.6), ("costs", 1.6, 2.0),
        ("3.5,", 2.0, 2.6), ("right?", 2.7, 3.1),
    )
    pieces = timed_pieces(text, words)
    assert "".join(p.text for p in pieces) == text
    assert [p.text for p in pieces] == ["Hi ", "there. ", "It ", "costs ", "3.5, ", "right?"]
    assert [(p.start, p.end) for p in pieces] == [w["timestamp"] for w in words]


def test_timed_pieces_carry_untimed_text():
    # Punctuation is not timed, a word the processor normalized is not found,
    # and text before the first timed word stays with it.
    text = "« Bonjour » , dit-elle ."
    words = _words(("Bonjour", 0.2, 0.7), ("DIT-ELLE", 0.9, 1.0), ("dit-elle", 1.0, 1.5))
    pieces = timed_pieces(text, words)
    assert [p.text for p in pieces] == ["« Bonjour » , ", "dit-elle ."]
    assert [(p.start, p.end) for p in pieces] == [(0.2, 0.7), (1.0, 1.5)]


def test_timed_pieces_without_words():
    assert timed_pieces("Hello.", []) == []
    assert timed_pieces("Hello.", _words(("nope", 0.0, 1.0))) == []


def test_split_sentences_on_terminal_punctuation():
    text = 'Hi. It is 3.5 now? "Yes!" she said'
    words = _words(
        ("Hi.", 0.0, 0.2), ("It", 0.5, 0.6), ("is", 0.6, 0.7), ("3.5", 0.7, 1.0), ("now?", 1.0, 1.3),
        ('"Yes!"', 1.5, 1.9), ("she", 2.0, 2.2), ("said", 2.2, 2.5),
    )
    sentences = split_sentences(timed_pieces(text, words))
    assert ["".join(p.text for p in s).strip() for s in sentences] == [
        "Hi.", "It is 3.5 now?", '"Yes!"', "she said",
    ]


def test_split_sentences_chinese_tokens():
    # Chinese is timed token by token, with no spaces and with ASCII commas.
    text = "他花了3.5元,很便宜。看上去不错！"
    words = _words(
        ("他", 0.0, 0.2), ("花了", 0.2, 0.5), ("3", 0.5, 0.7), (".", 0.7, 0.7), ("5", 0.7, 0.9), ("元", 0.9, 1.1),
        ("很", 1.2, 1.4), ("便宜", 1.4, 1.9), ("看上去", 2.4, 2.9), ("不错", 2.9, 3.4),
    )
    sentences = split_sentences(timed_pieces(text, words))
    assert ["".join(p.text for p in s) for s in sentences] == ["他花了3.5元,很便宜。", "看上去不错！"]
    assert [(s[0].start, s[-1].end) for s in sentences] == [(0.0, 1.9), (2.4, 3.4)]


def _sentence_texts(text: str, words: list[dict]) -> list[str]:
    return ["".join(p.text for p in s).strip() for s in split_sentences(timed_pieces(text, words))]


@pytest.mark.parametrize(("text", "words", "expected"), [
    # The tokenizer writes ！ and ？ as ASCII, and Chinese and Japanese put no space after them.
    ("你好!再见。", [("你", 0.0, 0.2), ("好", 0.2, 0.5), ("再", 0.9, 1.1), ("见", 1.1, 1.4)], ["你好!", "再见。"]),
    ("本当?はい。", [("本当", 0.0, 0.5), ("はい", 0.9, 1.3)], ["本当?", "はい。"]),
    ("走吧!」他说。", [("走", 0.0, 0.2), ("吧", 0.2, 0.5), ("他", 0.9, 1.1), ("说", 1.1, 1.4)], ["走吧!」", "他说。"]),
    # A period between digits is still not an end.
    ("花了3.5元!好。", [("花了", 0.0, 0.3), ("3", 0.3, 0.5), ("5", 0.5, 0.7), ("元", 0.7, 0.9), ("好", 1.2, 1.5)],
     ["花了3.5元!", "好。"]),
])
def test_split_sentences_on_normalized_cjk_marks(text, words, expected):
    assert _sentence_texts(text, _words(*words)) == expected


def test_split_sentences_on_greek_question_mark():
    words = _words(("Τι", 0.0, 0.2), ("κάνεις;", 0.2, 0.8), ("Καλά.", 1.2, 1.7))
    assert _sentence_texts("Τι κάνεις; Καλά.", words) == ["Τι κάνεις;", "Καλά."]


def test_semicolon_is_not_an_end_outside_greek():
    words = _words(("Wait;", 0.0, 0.4), ("stop.", 0.6, 1.0), ("Go.", 1.5, 1.8))
    assert _sentence_texts("Wait; stop. Go.", words) == ["Wait; stop.", "Go."]


def test_split_long_line_at_longest_middle_pause():
    words = _words(*((f"w{i}", float(i), i + 0.5) for i in range(10)))
    words[6]["timestamp"] = (6.4, 6.9)  # the longest pause sits before w6
    pieces = timed_pieces(" ".join(w["text"] for w in words), words)
    lines = split_long_line(pieces, max_seconds=8.0)
    assert [[p.text.strip() for p in line] for line in lines] == [
        ["w0", "w1", "w2", "w3", "w4", "w5"],
        ["w6", "w7", "w8", "w9"],
    ]
    assert split_long_line(pieces, max_seconds=60.0) == [pieces]
    assert split_long_line(pieces[:1], max_seconds=0.1) == [pieces[:1]]


class _StubInputs(dict):
    def to(self, device, dtype=None):
        self["moved_to"] = (device, dtype)
        return self


class _StubProcessor:
    def __init__(self, text: str, words: list[dict], alignment_error: str | None = None):
        self.text = text
        self.words = words
        self.alignment_error = alignment_error
        self.request: dict = {}
        self.align_kwargs: dict = {}
        self.decode_kwargs: dict = {}

    def apply_transcription_request(self, audio, language, transcript_mode):
        self.request = {"samples": len(audio), "language": language, "transcript_mode": transcript_mode}
        return _StubInputs(audio_chunk_index=[(0, None)], attention_mask="mask")

    def decode(self, sequences, skip_special_tokens, audio_chunk_index=None):
        self.decode_kwargs = {"skip_special_tokens": skip_special_tokens, "audio_chunk_index": audio_chunk_index}
        return [f" {self.text} "]

    def align_word_timestamps(self, transcripts, alignment_logits, attention_mask, language, audio_chunk_index):
        self.align_kwargs = {
            "transcripts": transcripts, "alignment_logits": alignment_logits, "attention_mask": attention_mask,
            "language": language, "audio_chunk_index": audio_chunk_index,
        }
        return [{
            "text": self.text, "chunks": self.words, "unaligned_words": [],
            "alignment_error": self.alignment_error,
        }]


class _StubModel:
    device = "cpu"
    dtype = torch.float32

    def __init__(self):
        self.generate_kwargs: dict = {}

    def generate(self, **kwargs):
        self.generate_kwargs = kwargs
        if kwargs["return_alignment_logits"]:
            return SimpleNamespace(sequences="sequences", alignment_logits="logits")
        return "sequences"


def _backend(text: str, words: list[dict], **kwargs) -> CohereTranscribeBackend:
    backend = CohereTranscribeBackend(**{"language": "en", **kwargs})
    backend._processor = _StubProcessor(text, words)
    backend._model = _StubModel()
    return backend


def test_cohere_transcribe_splits_sentences(stub_cohere):
    text = "Good morning. This Tuesday is Election Day."
    words = _words(
        ("Good", 0.0, 0.3), ("morning.", 0.3, 0.55), ("This", 0.65, 0.9), ("Tuesday", 0.9, 1.3),
        ("is", 1.3, 1.4), ("Election", 1.4, 1.9), ("Day.", 1.9, 2.2),
    )
    backend = _backend(text, words)
    segments = backend.transcribe(np.zeros(16000 * 3, dtype=np.float32), start_offset=10.0)

    assert [(s.text, s.start, s.end) for s in segments] == [
        ("Good morning.", 10.0, 10.55),
        ("This Tuesday is Election Day.", 10.65, 12.2),
    ]
    assert backend._processor.request == {"samples": 48000, "language": "en", "transcript_mode": "verbatim"}
    assert backend._model.generate_kwargs["return_alignment_logits"] is True
    assert backend._model.generate_kwargs["moved_to"] == ("cpu", torch.float32)
    assert backend._processor.align_kwargs == {
        "transcripts": [f" {text} "], "alignment_logits": "logits", "attention_mask": "mask",
        "language": "en", "audio_chunk_index": [(0, None)],
    }


def test_cohere_transcribe_without_sub_timestamps(stub_cohere):
    backend = _backend("Good morning. Thank you.", [], language=None, sub_timestamps=False, transcript_mode="clean")
    segments = backend.transcribe(np.zeros(16000 * 2, dtype=np.float32), start_offset=5.0)

    assert [(s.text, s.start, s.end) for s in segments] == [("Good morning. Thank you.", 5.0, 7.0)]
    assert backend._processor.request == {"samples": 32000, "language": None, "transcript_mode": "clean"}
    assert backend._model.generate_kwargs["return_alignment_logits"] is False
    assert backend._processor.decode_kwargs == {"skip_special_tokens": True, "audio_chunk_index": [(0, None)]}
    assert backend._processor.align_kwargs == {}


def test_cohere_transcribe_empty_text(stub_cohere):
    for sub_timestamps in (True, False):
        backend = _backend("", [], sub_timestamps=sub_timestamps)
        assert backend.transcribe(np.zeros(16000, dtype=np.float32)) == []


def test_cohere_transcribe_falls_back_when_no_word_is_timed(stub_cohere):
    backend = _backend("Hello there.", [])
    backend._processor.alignment_error = "too few frames"
    segments = backend.transcribe(np.zeros(16000 * 2, dtype=np.float32), start_offset=1.0)
    assert [(s.text, s.start, s.end) for s in segments] == [("Hello there.", 1.0, 3.0)]


def test_cohere_transcribe_caps_times_at_the_segment_end(stub_cohere):
    backend = _backend("One. Two.", _words(("One.", 0.2, 0.6), ("Two.", 0.9, 1.4)))
    segments = backend.transcribe(np.zeros(16000, dtype=np.float32), start_offset=2.0)
    assert [(s.text, s.start, s.end) for s in segments] == [("One.", 2.2, 2.6), ("Two.", 2.9, 3.0)]


def test_cohere_transcribe_splits_unpunctuated_run_on(stub_cohere):
    words = _words(*((f"w{i}", i * 4.0, i * 4.0 + 3.5) for i in range(10)))
    words[5]["timestamp"] = (21.0, 23.5)  # the longest pause sits before w5
    backend = _backend(" ".join(w["text"] for w in words), words)
    segments = backend.transcribe(np.zeros(16000 * 40, dtype=np.float32))
    assert [(s.text, s.start, s.end) for s in segments] == [
        ("w0 w1 w2 w3 w4", 0.0, 19.5),
        ("w5 w6 w7 w8 w9", 21.0, 39.5),
    ]


def test_cohere_transcribe_converts_chinese(stub_cohere):
    words = _words(("他", 0.0, 0.2), ("被", 0.2, 0.4), ("发现", 0.4, 0.9))
    backend = _backend("他被发现。", words, language="zh", chinese_conversion="traditional")
    segments = backend.transcribe(np.zeros(16000, dtype=np.float32))
    assert [s.text for s in segments] == ["他被發現。"]
