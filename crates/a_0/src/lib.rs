//! a.0 v1: where a time series is anomalous. Toto 2.0's encoder, ported to candle.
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
//! The weights file is a safetensors file that carries its config in the metadata.
//!
//! ```no_run
//! use a_0::{A0, Device};
//! use base::{AnomalyDetector, Series};
//!
//! let model = A0::load("runs/a0/a_0-v1.safetensors", &Device::Cpu)?;
//! let scores = model.detect(&Series::new(vec![vec![0.0; 1024]])?)?;
//! # Ok::<(), base::Error>(())
//! ```

mod device;
mod model;
mod scale;
mod toto;

pub use candle_core::Device;
pub use device::FromDeviceStr;
pub use model::A0;
