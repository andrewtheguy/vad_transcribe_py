"""Find where singing starts and ends inside VAD segments, using an AudioSet classifier.

Silero VAD treats sung vocals over a backing track as speech, so songs inside
podcasts reach the ASR backend as ordinary segments. This module scores each
segment with the Audio Spectrogram Transformer fine-tuned on AudioSet
(``MIT/ast-finetuned-audioset-10-10-0.4593``) and reports, along the segment's
own time line, how much the audio looks like singing.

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

AST sees a fixed 10 s window, and VAD segments are often shorter than that
(a song breaks into one segment per sung line). Each segment is therefore split
into spans of at most ``HOP_SECONDS``, and each span is scored by the 10 s of
stream audio centred on it: the segment plus the audio around it, as far as
the caller can supply (``timeline``'s ``context``). A short segment then gets
the song around it rather than padding. Where the score crosses the threshold
is only good to a few seconds, as a window also hears what comes after its span.
The caller turns the span scores into singing ranges, and ``place_start`` moves
a range's start to where the audio suggests it begins.
"""

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch

logger = logging.getLogger(__name__)

DEFAULT_SINGING_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
DEFAULT_SINGING_THRESHOLD = 0.5
DEFAULT_SINGING_HOLD_THRESHOLD = 0.4

SAMPLE_RATE = 16000
WINDOW_SECONDS = 10.0
# Longest span one window scores: the precision of singing start and end
# times. Halving it doubles the classifier's work (about 2.5 min per audio hour
# at 2.5 s on an M-series GPU).
HOP_SECONDS = 2.5
# Windows per classifier forward pass. Bounds memory on long VAD segments
# (Nemotron allows 30 min segments, about 720 windows).
BATCH_WINDOWS = 8

# Placing a range's start. Span scores alone put it seconds off, because each
# window also hears up to 5 s of what comes next.
# A start this close to the start of its VAD segment is moved there.
START_SEGMENT_SECONDS = 3.0
# Otherwise it moves to the end of the longest pause this close to it.
START_PAUSE_SECONDS = 5.0
# A pause: at least this long, and this far below the median level of the audio
# up to PAUSE_LEVEL_SECONDS either side of the start.
PAUSE_MIN_SECONDS = 0.2
PAUSE_DROP_DB = 14.0
PAUSE_LEVEL_SECONDS = 12.0
_PAUSE_FRAME_SECONDS = 0.05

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
class SingingTimeline:
    """Singing scores of one VAD segment, placed on the stream's clock.

    Span ``i`` is ``[edges[i], edges[i + 1])`` in seconds, scored by the window
    centred on it. The spans tile the segment from its start to its end.
    """
    edges: npt.NDArray[np.float64]
    """Span boundaries in stream seconds, one more than ``scores``."""
    scores: npt.NDArray[np.float32]
    """Per-span ``max(top singing-class score, Music * (1 - Speech))``."""
    singing: list[tuple[float, float]] | None = None
    """Parts of the segment inside a singing range, as (start, end) in stream seconds.

    Set by the caller that decides the ranges.
    """

    @property
    def start(self) -> float:
        return float(self.edges[0])

    @property
    def end(self) -> float:
        return float(self.edges[-1])

    def _clip(self, start: float, end: float) -> tuple[float, float]:
        return min(max(start, self.start), self.end), min(max(end, self.start), self.end)

    def mean_prob(self, start: float, end: float) -> float:
        """Duration-weighted mean score over ``[start, end]``, clipped to the segment.

        An empty or out-of-segment interval gets the score of the span nearest to it.
        """
        lo, hi = self._clip(start, end)
        overlap = np.clip(np.minimum(self.edges[1:], hi) - np.maximum(self.edges[:-1], lo), 0.0, None)
        total = overlap.sum()
        if total <= 0:
            index = int(np.searchsorted(self.edges, lo, side="right")) - 1
            return float(self.scores[min(max(index, 0), len(self.scores) - 1)])
        return float((overlap * self.scores).sum() / total)

    def singing_fraction(self, start: float, end: float) -> float:
        """Share of ``[start, end]``, clipped to the segment, inside a singing range; needs ``singing`` set.

        An empty or out-of-segment interval is 1 or 0: whether its nearest point is inside one.
        """
        assert self.singing is not None, "singing ranges not decided yet"
        lo, hi = self._clip(start, end)
        if hi <= lo:
            return float(any(a <= lo <= b for a, b in self.singing))
        return sum(max(0.0, min(b, hi) - max(a, lo)) for a, b in self.singing) / (hi - lo)


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return "mps" if device == "metal" else device
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def plan_windows(
    n_samples: int,
    seg_lo: int,
    seg_hi: int,
    sample_rate: int = SAMPLE_RATE,
    window_seconds: float = WINDOW_SECONDS,
    hop_seconds: float = HOP_SECONDS,
) -> tuple[npt.NDArray[np.float64], list[int]]:
    """Split a segment into spans and place a classifier window on each.

    The segment is samples ``[seg_lo, seg_hi)`` of an ``n_samples`` signal that
    may hold context on either side. It is cut into equal spans of at most
    ``hop_seconds``. Each span's window is ``window_seconds`` centred on the
    span, moved inward where the signal ends; a signal shorter than one window
    is one window, padded by the feature extractor.

    Returns the span edges in samples of the signal (one more than the spans)
    and each span's window start sample.
    """
    length = seg_hi - seg_lo
    n_spans = max(1, int(np.ceil(length / (hop_seconds * sample_rate))))
    edges = seg_lo + np.arange(n_spans + 1, dtype=np.float64) * length / n_spans
    window = int(window_seconds * sample_rate)
    if n_samples <= window:
        return edges, [0] * n_spans
    centres = (edges[:-1] + edges[1:]) / 2
    starts = np.clip(np.round(centres - window / 2), 0, n_samples - window).astype(int)
    return edges, [int(x) for x in starts]


def place_start(audio: npt.NDArray[np.float32], start: float, earliest: float, latest: float) -> float:
    """Move a singing range's rough start to where the singing likely begins.

    ``audio`` is the VAD segment, and all times are seconds into it. A start
    within ``START_SEGMENT_SECONDS`` of the segment's start moves there: speech
    or singing began there after a silence. Any other moves to the end of the
    longest pause within ``START_PAUSE_SECONDS`` (the nearest of equals), as
    talk and a song or jingle after it usually have one between them. Without
    a pause it stays.

    The result is kept within ``[earliest, latest]``: after the range before it
    (0 if the segment has none), and no later than where its own range's last
    span begins. So a one-span range never starts later, even if a pause inside
    it would fit better; allowing that can leave a range of almost no length.
    """
    if earliest <= 0 and start <= START_SEGMENT_SECONDS:
        return 0.0
    frame = int(_PAUSE_FRAME_SECONDS * SAMPLE_RATE)
    first = max(0, int((start - PAUSE_LEVEL_SECONDS) * SAMPLE_RATE))
    nearby = audio[first:int((start + PAUSE_LEVEL_SECONDS) * SAMPLE_RATE)]
    n_frames = len(nearby) // frame
    if n_frames == 0:
        return start
    rms = np.sqrt(np.square(nearby[:n_frames * frame], dtype=np.float64).reshape(n_frames, frame).mean(axis=1))
    levels = 20 * np.log10(rms + 1e-6)
    quiet = levels < np.median(levels) - PAUSE_DROP_DB
    # Frame indices where a quiet run begins and ends.
    changes = np.flatnonzero(np.diff(np.concatenate([[False], quiet, [False]]).astype(np.int8)))
    pauses: list[tuple[int, float, float]] = []  # length, minus the distance, end
    for begin, end in zip(changes[::2].tolist(), changes[1::2].tolist()):
        at = (first + end * frame) / SAMPLE_RATE
        distance = abs(at - start)
        if ((end - begin) * frame >= PAUSE_MIN_SECONDS * SAMPLE_RATE
                and distance <= START_PAUSE_SECONDS and earliest <= at <= latest):
            pauses.append((end - begin, -distance, at))
    return max(pauses)[2] if pauses else start


class SingingDetector:
    """Score audio for singing with an AudioSet AST classifier."""

    def __init__(
        self,
        model_name: str = DEFAULT_SINGING_MODEL,
        device: str | None = None,
    ):
        # Imported here so the CLI can read this module's defaults without
        # paying for the transformers import unless --flag-singing is used.
        from transformers import ASTFeatureExtractor, ASTForAudioClassification

        self.device = _resolve_device(device)
        logger.info("Loading singing classifier %s on %s...", model_name, self.device)
        self.feature_extractor = ASTFeatureExtractor.from_pretrained(model_name)
        self.model = ASTForAudioClassification.from_pretrained(model_name)
        self.model.to(self.device)
        self.model.eval()

        id2label = self.model.config.id2label
        if not id2label:
            raise ValueError(f"{model_name} has no id2label mapping; expected an AudioSet classifier")
        label2id = {label: int(i) for i, label in id2label.items()}
        self.singing_ids = [label2id[label] for label in SINGING_LABELS]
        self.music_id = label2id[MUSIC_LABEL]
        self.speech_id = label2id[SPEECH_LABEL]

    def window_probs(self, windows: list[npt.NDArray[np.float32]]) -> npt.NDArray[np.float32]:
        """Return sigmoid scores per window, shape ``(n_windows, n_classes)``."""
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

    def timeline(
        self,
        audio: npt.NDArray[np.float32],
        start: float = 0.0,
        before: npt.NDArray[np.float32] | None = None,
        after: npt.NDArray[np.float32] | None = None,
    ) -> SingingTimeline:
        """Score a segment of 16 kHz mono float32 audio that begins ``start`` seconds into the stream.

        ``before`` and ``after`` are the stream audio just before and after the
        segment, used only as window context.
        """
        before = before if before is not None else np.zeros(0, dtype=np.float32)
        after = after if after is not None else np.zeros(0, dtype=np.float32)
        signal = np.concatenate([before, audio, after]).astype(np.float32, copy=False)
        edges, starts = plan_windows(len(signal), len(before), len(before) + len(audio))
        window = int(WINDOW_SECONDS * SAMPLE_RATE)
        unique = sorted(set(starts))
        probs = self.window_probs([signal[s:s + window] for s in unique])
        probs = probs[[unique.index(s) for s in starts]]
        singing_class = probs[:, self.singing_ids].max(axis=1)
        music_not_speech = probs[:, self.music_id] * (1.0 - probs[:, self.speech_id])
        return SingingTimeline(
            edges=start + (edges - len(before)) / SAMPLE_RATE,
            scores=np.maximum(singing_class, music_not_speech).astype(np.float32),
        )
