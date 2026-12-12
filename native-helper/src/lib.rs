use numpy::PyReadonlyArray1;
use ort::{session::Session, value::TensorRef};
use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
};

const MODEL: &[u8] = include_bytes!("../models/silero_vad.onnx");

fn runtime_error(error: impl std::fmt::Display) -> PyErr {
    PyRuntimeError::new_err(format!("Silero VAD: {error}"))
}

#[pyclass(module = "vad_transcribe_py._native")]
struct SileroVad {
    session: Session,
    sample_rate: i64,
    // Silero prepends 4 ms of prior samples to each 32 ms window.
    input: Vec<f32>,
    state: [f32; 256],
}

#[pymethods]
impl SileroVad {
    #[new]
    fn new(py: Python<'_>, runtime_path: &str, sample_rate: i64) -> PyResult<Self> {
        let context = match sample_rate {
            8000 => 32,
            16000 => 64,
            _ => {
                return Err(PyValueError::new_err(
                    "Silero VAD requires 8000 or 16000 Hz",
                ))
            }
        };
        static ENV: pyo3::sync::PyOnceLock<ort::environment::Environment> =
            pyo3::sync::PyOnceLock::new();
        let env = ENV.get_or_try_init(py, || {
            ort::init_from(runtime_path)
                .map_err(runtime_error)?
                .build()
                .map_err(runtime_error)
        })?;
        let session = Session::builder(env)
            .map_err(runtime_error)?
            .with_intra_threads(1)
            .map_err(runtime_error)?
            .with_inter_threads(1)
            .map_err(runtime_error)?
            .commit_from_memory(MODEL)
            .map_err(runtime_error)?;
        Ok(Self {
            session,
            sample_rate,
            input: vec![0.; context * 9],
            state: [0.; 256],
        })
    }

    fn reset_states(&mut self) {
        self.state.fill(0.);
        self.input.fill(0.);
    }

    fn probability(&mut self, audio: PyReadonlyArray1<'_, f32>) -> PyResult<f32> {
        let context = self.input.len() / 9;
        let samples = audio.as_array();
        if samples.len() != context * 8 {
            return Err(PyValueError::new_err(format!(
                "Expected {} samples",
                context * 8
            )));
        }
        for (dest, src) in self.input[context..].iter_mut().zip(samples) {
            *dest = *src;
        }
        let rate = [self.sample_rate];
        let scalar: [usize; 0] = [];
        let input = TensorRef::from_array_view(([1, self.input.len()], self.input.as_slice()))
            .map_err(runtime_error)?;
        let state = TensorRef::from_array_view(([2, 1, 128], self.state.as_slice()))
            .map_err(runtime_error)?;
        let sr = TensorRef::from_array_view((scalar, rate.as_slice())).map_err(runtime_error)?;
        let outputs = self
            .session
            .run(ort::inputs!["input" => input, "state" => state, "sr" => sr])
            .map_err(runtime_error)?;
        let probability = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(runtime_error)?
            .1[0];
        self.state.copy_from_slice(
            outputs[1]
                .try_extract_tensor::<f32>()
                .map_err(runtime_error)?
                .1,
        );
        self.input.copy_within(samples.len().., 0);
        Ok(probability)
    }
}

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SileroVad>()
}
