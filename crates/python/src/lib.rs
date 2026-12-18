//! The models for Python, through pyo3. Built with maturin into the module `relaier`:
//!
//! ```text
//! maturin develop --release   # from the repository root
//! ```
//!
//! ```python
//! from relaier import A0
//!
//! model = A0("runs/a0/a_0-v1.safetensors")  # or device="metal", "cuda", "cuda:1"
//! model = A0.from_hf("owner/a_0", "a_0-v1.safetensors")  # from the Hugging Face Hub
//! logits = model.detect(series)  # [channels, steps] or [steps] -> [steps]
//! ```

use a_0::{Device, FromDeviceStr, HfRef, Weights};
use base::{AnomalyDetector, Error, Scores, Series};
use numpy::{AllowTypeChange, PyArray1, PyArrayLikeDyn};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

fn to_py(error: Error) -> PyErr {
    match error {
        Error::Input(_) => PyValueError::new_err(error.to_string()),
        Error::Weights(_) | Error::Model(_) => PyRuntimeError::new_err(error.to_string()),
    }
}

/// A `[channels, steps]` or `[steps]` array (of any real dtype) as a series.
fn series(array: PyArrayLikeDyn<'_, f32, AllowTypeChange>) -> PyResult<Series> {
    let array = array.as_array();
    let channels = match array.ndim() {
        1 => vec![array.iter().copied().collect()],
        2 => array
            .outer_iter()
            .map(|c| c.iter().copied().collect())
            .collect(),
        n => {
            return Err(PyValueError::new_err(format!(
                "a series is [channels, steps] or [steps], not {n}-dimensional"
            )));
        }
    };
    Series::new(channels).map_err(to_py)
}

/// The a.0 v1 model: one anomaly logit per time step, over all channels together.
#[pyclass(frozen, module = "relaier")]
struct A0(a_0::A0);

impl A0 {
    fn load(py: Python<'_>, weights: Weights, device: &str) -> PyResult<Self> {
        let device = Device::from_device_str(device).map_err(to_py)?;
        py.detach(|| a_0::A0::load(&weights, &device))
            .map(Self)
            .map_err(to_py)
    }

    fn scores(&self, py: Python<'_>, series: Series) -> PyResult<Scores> {
        py.detach(|| self.0.detect(&series)).map_err(to_py)
    }
}

#[pymethods]
impl A0 {
    /// Load a file written by `python -m justin.a_0.export`, onto "cpu", "metal" (Apple GPUs; needs
    /// the feature `metal`) or "cuda" (NVIDIA GPUs; needs the feature `cuda`). A GPU may carry an
    /// index, as in "cuda:1"; without one it is GPU 0.
    #[new]
    #[pyo3(signature = (path, device = "cpu"))]
    fn new(py: Python<'_>, path: std::path::PathBuf, device: &str) -> PyResult<Self> {
        Self::load(py, Weights::Path(path), device)
    }

    /// Load `file` from the model repository `repo` ("owner/name") on the Hugging Face Hub, at
    /// `revision` (a branch, tag or commit; default `main`). Downloaded into the Hugging Face cache,
    /// or read from it when there already.
    #[staticmethod]
    #[pyo3(signature = (repo, file, revision = None, device = "cpu"))]
    fn from_hf(
        py: Python<'_>,
        repo: String,
        file: String,
        revision: Option<String>,
        device: &str,
    ) -> PyResult<Self> {
        let hf = HfRef {
            repo,
            file,
            revision,
        };
        Self::load(py, Weights::Hf(hf), device)
    }

    /// The model's name and version, e.g. `a_0-v1`.
    #[getter]
    fn name(&self) -> &str {
        self.0.name()
    }

    /// One logit per step of `series`: [channels, steps], or [steps] for one channel, oldest step
    /// first. NaN and infinity mean "no data".
    fn detect<'py>(
        &self,
        py: Python<'py>,
        series: PyArrayLikeDyn<'py, f32, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let scores = self.scores(py, self::series(series)?)?;
        Ok(PyArray1::from_vec(py, scores.logits))
    }

    /// `detect` through a sigmoid: 0 to 1, but only as calibrated as the model is.
    fn probabilities<'py>(
        &self,
        py: Python<'py>,
        series: PyArrayLikeDyn<'py, f32, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let scores = self.scores(py, self::series(series)?)?;
        Ok(PyArray1::from_vec(py, scores.probabilities()))
    }

    fn __repr__(&self) -> String {
        format!("A0(name={:?})", self.0.name())
    }
}

/// The relaier models from Rust. So far `A0`, which says where a time series is anomalous.
#[pymodule]
fn relaier(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<A0>()
}
