"""Flag VAD segments that are likely singing, using an AudioSet classifier.

Silero VAD treats sung vocals over a backing track as speech, so songs inside
podcasts reach the ASR backend as ordinary segments. This module scores each
segment with the Audio Spectrogram Transformer fine-tuned on AudioSet
(``MIT/ast-finetuned-audioset-10-10-0.4593``) and reports how much the audio
looks like singing.

AudioSet is multi-label, so each class gets an independent sigmoid score. Two
signals feed the singing score, taken per window:

* the highest score among the singing/vocal-music classes (``Singing``,
  ``Female singing``, ``Song``, ...), and
* ``Music * (1 - Speech)``: the audio sounds like music and not like speech.

The second signal does most of the work in practice. AST rarely gives soft or
lullaby-style songs a high ``Singing`` score, but it rates them ``Music`` near
1.0 and ``Speech`` near 0. Speech over a music bed (intros, radio drama) scores
high on both ``Music`` and ``Speech``, so the product stays low. Because this
module only scores segments the VAD already judged to contain voice, "music
that is not speech" there almost always means sung vocals. Unaccompanied
singing (a cappella) is not a target and may score low.

AST sees a fixed ~10.24 s window. Longer segments are split into overlapping
windows; the segment score is the mean of the window scores, so a long talk
segment with a short song tail is not flagged by the tail alone. The per-window
maximum is reported alongside it.
"""

import logging
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import torch

logger = logging.getLogger(__name__)

DEFAULT_SINGING_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_SINGING_THRESHOLD = 0.5

SAMPLE_RATE = 16000
WINDOW_SECONDS = 10.0
HOP_SECONDS = 5.0
# A trailing window shorter than this is dropped when earlier windows exist:
# a sliver of audio padded to 10 s gives an unreliable score.
MIN_TAIL_SECONDS = 2.0
# Windows per classifier forward pass. Bounds memory on long VAD segments
# (Nemotron allows 30 min segments, about 360 windows).
BATCH_WINDOWS = 8

SINGING_LABELS = (
    "Singing",
    "Male singing",
    "Female singing",
    "Child singing",
    "Synthetic singing",
    "Choir",
    "Yodeling",
    "Rapping",
    "Humming",
    "Vocal music",
    "A capella",
    "Song",
)
MUSIC_LABEL = "Music"
SPEECH_LABEL = "Speech"


@dataclass
class SingingScore:
    """Singing classification for one stretch of audio."""
    singing_prob: float
    """Mean over windows of ``max(top singing-class score, Music * (1 - Speech))``."""
    singing_prob_max: float
    """Highest per-window singing score."""
    singing_class_prob: float
    """Mean over windows of the top singing-class score alone."""
    music_prob: float
    """Mean over windows of the ``Music`` class score."""
    speech_prob: float
    """Mean over windows of the ``Speech`` class score."""
    top_labels: list[tuple[str, float]] = field(default_factory=list)
    """Highest-scoring AudioSet classes, averaged over windows."""

    def is_singing(self, threshold: float = DEFAULT_SINGING_THRESHOLD) -> bool:
        return self.singing_prob >= threshold


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return "mps" if device == "metal" else device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def split_windows(
    audio: npt.NDArray[np.float32],
    sample_rate: int = SAMPLE_RATE,
    window_seconds: float = WINDOW_SECONDS,
    hop_seconds: float = HOP_SECONDS,
    min_tail_seconds: float = MIN_TAIL_SECONDS,
) -> list[npt.NDArray[np.float32]]:
    """Split audio into overlapping windows for the classifier.

    Audio no longer than one window is returned whole. The last window is
    aligned to the end of the audio so no samples are left out.
    """
    window = int(window_seconds * sample_rate)
    hop = int(hop_seconds * sample_rate)
    if len(audio) <= window:
        return [audio]
    starts = list(range(0, len(audio) - window + 1, hop))
    last_end = starts[-1] + window
    if len(audio) - last_end >= int(min_tail_seconds * sample_rate):
        starts.append(len(audio) - window)
    return [audio[s:s + window] for s in starts]


class SingingDetector:
    """Score audio for singing with an AudioSet AST classifier."""

    def __init__(
        self,
        model_name: str = DEFAULT_SINGING_MODEL,
        device: str | None = None,
        top_k: int = 5,
    ):
        # Imported here so the CLI can read this module's defaults without
        # paying for the transformers import unless --flag-singing is used.
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.device = _resolve_device(device)
        self.top_k = top_k
        logger.info("Loading singing classifier %s on %s...", model_name, self.device)
        self.feature_extractor = ASTFeatureExtractor.from_pretrained(model_name)
        self.model = ASTForAudioClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        id2label = self.model.config.id2label
        if not id2label:
            raise ValueError(f"{model_name} has no id2label mapping; expected an AudioSet classifier")
        self.labels: dict[int, str] = {int(i): label for i, label in id2label.items()}
        label2id = {label: i for i, label in self.labels.items()}
        self.singing_ids = [label2id[label] for label in SINGING_LABELS]
        self.music_id = label2id[MUSIC_LABEL]
        self.speech_id = label2id[SPEECH_LABEL]

    def window_probs(self, audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Return per-window sigmoid scores, shape ``(n_windows, n_classes)``."""
        windows = split_windows(audio)
        probs = np.concatenate(
            [self._batch_probs(windows[i:i + BATCH_WINDOWS]) for i in range(0, len(windows), BATCH_WINDOWS)],
            axis=0,
        )
        if self.device == "mps":
            # The MPS allocator keeps freed buffers cached for reuse and never
            # gives them back on its own. In the same process as an MLX ASR
            # backend, which has its own Metal cache, that held memory adds up.
            torch.mps.empty_cache()
        return probs

    @torch.inference_mode()
    def _batch_probs(self, windows: list[npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
        """Sigmoid scores for one batch of windows; its device tensors are freed on return."""
        inputs = self.feature_extractor(windows, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        logits = self.model(input_values=inputs["input_values"].to(self.device)).logits
        return torch.sigmoid(logits.float()).cpu().numpy()

    def score(self, audio: npt.NDArray[np.float32]) -> SingingScore:
        """Score 16 kHz mono float32 audio."""
        probs = self.window_probs(audio)
        singing_class = probs[:, self.singing_ids].max(axis=1)
        music_not_speech = probs[:, self.music_id] * (1.0 - probs[:, self.speech_id])
        singing_per_window = np.maximum(singing_class, music_not_speech)
        mean_probs = probs.mean(axis=0)
        top = np.argsort(mean_probs)[::-1][: self.top_k]
        return SingingScore(
            singing_prob=float(singing_per_window.mean()),
            singing_prob_max=float(singing_per_window.max()),
            singing_class_prob=float(singing_class.mean()),
            music_prob=float(mean_probs[self.music_id]),
            speech_prob=float(mean_probs[self.speech_id]),
            top_labels=[(self.labels[int(i)], float(mean_probs[i])) for i in top],
        )
