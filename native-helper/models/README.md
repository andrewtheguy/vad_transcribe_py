# Silero VAD model

`silero_vad.onnx` is the unmodified 8/16 kHz model from
[`silero-vad==6.3`](https://pypi.org/project/silero-vad/6.3/),
at `silero_vad/data/silero_vad.onnx` inside the wheel.
Its [MIT license](LICENSE) ships with the extension.

SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`

When updating, copy the model and license from the same upstream wheel.
Compare per-window probabilities and segment boundaries at both sample rates
against the upstream ONNX wrapper before updating the regression fixtures.
