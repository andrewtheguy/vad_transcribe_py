"""Regression checks against the Silero 6.3 ONNX wrapper."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
from scipy.io import wavfile

from vad_transcribe_py.vad_processor import SpeechDetector, get_window_size_samples


@pytest.mark.parametrize(("rate", "expected"), [
    (8000, [0.15773669, 0.19333380, 0.10217726, 0.02735329]),
    (16000, [0.01081964, 0.07033041, 0.08355856, 0.03429383]),
])
def test_native_vad_history_and_reset(rate, expected):
    sr, pcm = wavfile.read(Path(__file__).parents[1] / "samples" / "samples_jfk.wav")
    size = get_window_size_samples(rate)
    audio = pcm[::sr // rate].astype(np.float32) / 32768
    windows = audio[:size * len(expected)].reshape(-1, size)
    detector = SpeechDetector(sample_rate=rate)
    for _ in range(2):
        scores = [detector._speech_probability(window) for window in windows]
        np.testing.assert_allclose(scores, expected, atol=1e-5)
        detector.reset()


def test_native_vad_rejects_invalid_frame():
    detector = SpeechDetector()
    with pytest.raises(ValueError, match="512 samples"):
        detector._speech_probability(np.zeros(511, dtype=np.float32))


def test_cli_vad_does_not_import_torch():
    subprocess.run([sys.executable, "-c", """
import sys
import numpy as np
from vad_transcribe_py.cli import SpeechDetector
detector = SpeechDetector()
assert not detector.process_window(np.zeros(512, dtype=np.float32), 0.0)
assert "torch" not in sys.modules
"""], check=True)
