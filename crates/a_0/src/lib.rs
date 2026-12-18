//! a.0 v1: where a time series is anomalous. A port of `justin/a_0/toto.py` to candle.
//!
//! Each channel is scaled by its median and spread over the whole series and cut into 32-step
//! patches, which the fine-tuned Toto 2.0 4M reads (LoRA merged into its weights). A softmax over
//! the channels gives one vector per patch, and the head one logit per 16 steps. Series are
//! left-padded, so the last patch ends at the last step.
//!
//! Not strictly causal: the scale comes from the whole series, and a step sees the rest of its patch.
//!
//! Runs on the CPU, on Apple GPUs with the feature `metal`, or on NVIDIA GPUs with the feature
//! `cuda`. [`FromDeviceStr`] picks one by name: `cpu`, `metal`, `cuda`, or `cuda:1` for the second GPU.
//!
//! The weights file comes from `python -m justin.a_0.export`, and is read from a local path or a
//! model repository on the Hugging Face Hub ([`Weights`]).
//!
//! ```no_run
//! use a_0::{A0, Device};
//! use base::{AnomalyDetector, HfRef, Series, Weights};
//!
//! let model = A0::load(&Weights::Path("runs/a0/a_0-v1.safetensors".into()), &Device::Cpu)?;
//! // or from the Hub, cached under ~/.cache/huggingface:
//! let hf = HfRef { repo: "owner/a_0".into(), file: "a_0-v1.safetensors".into(), revision: None };
//! let model = A0::load(&Weights::Hf(hf), &Device::Cpu)?;
//! let scores = model.detect(&Series::new(vec![vec![0.0; 1024]])?)?;
//! # Ok::<(), base::Error>(())
//! ```

mod device;
mod model;
mod scale;
mod toto;

pub use base::{HfRef, Weights};
pub use candle_core::Device;
pub use device::FromDeviceStr;
pub use model::A0;
