"""Whisper backend using HuggingFace Transformers."""

import logging
from typing import Any

import numpy as np
import numpy.typing as npt
import torch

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
    WHISPER_HARD_LIMIT_NO_SUB_TIMESTAMPS_SECONDS,
    WHISPER_HARD_LIMIT_SECONDS,
    WHISPER_SOFT_LIMIT_SECONDS,
)

logger = logging.getLogger(__name__)

WHISPER_DEFAULT_MODEL = "large-v3-turbo"

# Models that need language code remapping (e.g. yue → zh)
_MODEL_LANGUAGE_OVERRIDES: dict[str, dict[str, str]] = {
    "alvanlii/whisper-small-cantonese": {"yue": "zh"},
}


def _get_device_and_dtype(device: str | None = None) -> tuple[str, torch.dtype]:
    """Resolve device and dtype for Whisper.

    When *device* is ``None``, auto-detect: cuda > mps > cpu.
    """
    if device is None:
        if torch.cuda.is_available():
            resolved = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            resolved = "mps"
        else:
            resolved = "cpu"
    else:
        resolved = device

    if resolved == "cuda":
        return "cuda:0", torch.float16
    elif resolved == "mps":
        return "mps", torch.float16
    else:
        return "cpu", torch.float32


def _resolve_whisper_model_id(model: str) -> str:
    """Resolve short whisper model name to full HuggingFace model ID."""
    if '/' in model:
        return model
    return f"openai/whisper-{model}"


def _resolve_whisper_language(language: str | None, model: str, generation_config: Any) -> str | None:
    """Map --language to the code *model* generates with. None means no language is passed.

    Support depends on the model: only the large-v3 models have Cantonese, and the
    English-only (``.en``) ones do not accept a language at all, not even ``en``.
    """
    if not language:
        return None
    from transformers.models.whisper.tokenization_whisper import TO_LANGUAGE_CODE

    # Whisper also takes language names, such as "english".
    code = TO_LANGUAGE_CODE.get(language.lower(), language)
    code = _MODEL_LANGUAGE_OVERRIDES.get(model, {}).get(code.lower(), code)

    if getattr(generation_config, "is_multilingual", None) is False:
        resolve_language(code, ("en",), 'whisper', model)
        return None
    lang_to_id = getattr(generation_config, "lang_to_id", None)
    if not lang_to_id:
        # Transformers rejects any language for these models, but only once it generates.
        raise ValueError(
            f"Whisper model {model} does not list its languages (no lang_to_id in its "
            "generation_config.json), so --language cannot be used with it."
        )
    return resolve_language(code, [token.strip("<|>") for token in lang_to_id], 'whisper', model)


class WhisperBackend(TranscriberBase):
    """Transcriber backend using Whisper via HuggingFace Transformers."""

    def __init__(
        self,
        language: str | None,
        model: str,
        chinese_conversion: ChineseConversion = 'none',
        num_threads: int | None = None,
        condition: bool = True,
        sub_timestamps: bool = True,
        device: str | None = None,
    ):
        super().__init__(language, chinese_conversion, num_threads)
        self.model = model
        self.pipe: Any = None
        self._condition = condition
        self._sub_timestamps = sub_timestamps
        self._prompt_ids: Any = None
        self._prior_line: str = ""
        self._prior_last_chunk: str = ""
        self._processor: Any = None
        self._requested_device = device
        self._device: str = "cpu"

        if num_threads is not None:
            torch.set_num_threads(num_threads)

        logger.info("Loading %s model...", self.model)
        self._load_whisper()

    @property
    def hard_limit_seconds(self) -> int:
        # HF's pipeline only does long-form decoding when return_timestamps=True;
        # with --no-sub-timestamps it falls back to single-window inference and
        # would error on audio past Whisper's native 30s window.
        if self._sub_timestamps:
            return WHISPER_HARD_LIMIT_SECONDS
        return WHISPER_HARD_LIMIT_NO_SUB_TIMESTAMPS_SECONDS

    @property
    def soft_limit_seconds(self) -> float | None:
        return WHISPER_SOFT_LIMIT_SECONDS

    def _load_whisper(self) -> None:
        """Load Whisper model via HuggingFace Transformers pipeline."""
        try:
            from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, GenerationConfig, pipeline
        except ImportError:
            raise ImportError(
                "transformers is not installed. "
                "To use transcription, install with: uv pip install -e '.[transcribe]'. "
                "For VAD-only mode without transcription, use the 'split' command instead."
            )

        model_id = _resolve_whisper_model_id(self.model)
        self._device, torch_dtype = _get_device_and_dtype(device=self._requested_device)

        # Fail on an unsupported language before downloading or loading the weights.
        if self.language:
            try:
                generation_config = GenerationConfig.from_pretrained(model_id)
            except OSError as e:  # missing or malformed file, or a wrong model name; the message says which
                raise ValueError(f"Cannot read the generation config of Whisper model {self.model}: {e}") from e
            self.language = _resolve_whisper_language(self.language, self.model, generation_config)

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, dtype=torch_dtype, low_cpu_mem_usage=True, use_safetensors=True
        )
        model.to(self._device)

        self._processor = AutoProcessor.from_pretrained(model_id)

        self.pipe = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=self._processor.tokenizer,
            feature_extractor=self._processor.feature_extractor,
            dtype=torch_dtype,
            device=self._device,
        )

        logger.info("Whisper model loaded: %s on %s", model_id, self._device)

    def transcribe(self, audio: npt.NDArray[np.float32], start_offset: float = 0.0) -> list[TranscribedSegment]:
        """Transcribe audio and return segments with sub-sentence timestamps."""
        generate_kwargs: dict[str, Any] = {
            "language": self.language or None,
            "condition_on_prev_tokens": True,
            # "compression_ratio_threshold": 1.35,
            # "logprob_threshold": -1.0,
            # "no_speech_threshold": 0.6,
            # "temperature": (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        }
        used_prompt = self._prompt_ids is not None
        if used_prompt:
            generate_kwargs["prompt_ids"] = self._prompt_ids

        result = self.pipe(
            audio.copy(),
            return_timestamps=self._sub_timestamps,
            generate_kwargs=generate_kwargs,
        )

        prompt_retry = False
        last_chunk_text = ""
        if self._sub_timestamps:
            chunks = list(result["chunks"])
            repeat_index: int | None = None
            for i, chunk in enumerate(chunks):
                predecessor = chunks[i - 1]["text"] if i >= 1 else self._prior_last_chunk
                if predecessor and is_near_duplicate(chunk["text"], predecessor):
                    repeat_index = i
                    break

            if repeat_index is not None and (repeat_index >= 1 or used_prompt):
                trim_start_sec = chunks[repeat_index]["timestamp"][0]
                if trim_start_sec is not None:
                    trim_start_samples = int(trim_start_sec * TARGET_SAMPLE_RATE)
                    trimmed = audio[trim_start_samples:]
                    logger.info("Retrying from %.2fs (sub-segment repetition)", trim_start_sec)
                    generate_kwargs.pop("prompt_ids", None)
                    retry_result = self.pipe(
                        trimmed.copy(),
                        return_timestamps=True,
                        generate_kwargs=generate_kwargs,
                    )
                    new_chunks = [
                        {
                            "text": c["text"],
                            "timestamp": (
                                c["timestamp"][0] + trim_start_sec,
                                (c["timestamp"][1] + trim_start_sec) if c["timestamp"][1] is not None else None,
                            ),
                        }
                        for c in retry_result["chunks"]
                    ]
                    chunks = chunks[:repeat_index] + new_chunks
                    prompt_retry = True

            segments = [
                self._make_segment(
                    chunk["text"],
                    start_offset + chunk["timestamp"][0],
                    start_offset + (chunk["timestamp"][1] if chunk["timestamp"][1] is not None else len(audio) / TARGET_SAMPLE_RATE),
                    prompt_retry=(prompt_retry and repeat_index is not None and idx >= repeat_index),
                )
                for idx, chunk in enumerate(chunks)
            ]
            if chunks:
                last_chunk_text = chunks[-1]["text"].strip()
        else:
            text = result["text"]
            if used_prompt and is_near_duplicate(text, self._prior_line):
                logger.info("Retrying segment without conditioning prompt (near-duplicate of prior)")
                generate_kwargs.pop("prompt_ids", None)
                result = self.pipe(
                    audio.copy(),
                    return_timestamps=False,
                    generate_kwargs=generate_kwargs,
                )
                text = result["text"]
                prompt_retry = True
            segments = [self._make_segment(text, start_offset, start_offset + len(audio) / TARGET_SAMPLE_RATE, prompt_retry=prompt_retry)]
            last_chunk_text = text.strip()

        # Update prompt with this segment's output for next-segment conditioning
        if self._condition and segments:
            output_text = " ".join(seg.text for seg in segments)
            safe = conditioning_context(output_text, self._prior_line)
            if safe:
                self._prompt_ids = self._processor.get_prompt_ids(safe, return_tensors="pt").to(self._device)
            else:
                self._prompt_ids = None
            self._prior_line = output_text.strip()
            self._prior_last_chunk = last_chunk_text

        return segments
