use std::path::Path;

use base::{AnomalyDetector, Error, HfRef, Result, Scores, Series, Weights};
use candle_core::{DType, Device, Module, Tensor};
use candle_nn::{LayerNorm, Linear, VarBuilder, layer_norm, linear, ops};
use hf_hub::HFClientSync;
use safetensors::SafeTensors;
use serde::Deserialize;

use crate::scale::robust_scale;
use crate::toto::{Toto, TotoConfig};

/// PyTorch's default layer norm epsilon.
const LAYER_NORM_EPS: f64 = 1e-5;

/// The `config` entry of the weights file's metadata.
#[derive(Debug, Deserialize)]
struct Config {
    name: String,
    /// Scaled values are clipped to +-clip.
    clip: f32,
    /// Time steps per logit; divides the patch size.
    logit_every: usize,
    toto: TotoConfig,
}

/// The a.0 v1 model.
pub struct A0 {
    name: String,
    clip: f32,
    logit_every: usize,
    patch: usize,
    toto: Toto,
    pool_norm: LayerNorm,
    pool_score: Linear,
    norm: LayerNorm,
    head: Linear,
    device: Device,
}

impl A0 {
    /// Load weights written by `python -m justin.a_0.export`, from a local file or the Hugging
    /// Face Hub.
    pub fn load(weights: &Weights, device: &Device) -> Result<Self> {
        match weights {
            Weights::Path(path) => Self::load_path(path, device),
            Weights::Hf(hf) => Self::load_hf(hf, device),
        }
    }

    /// Download the file into the Hugging Face cache (unless it is there already), then load it.
    fn load_hf(hf: &HfRef, device: &Device) -> Result<Self> {
        let wrong = |what: String| Error::Weights(format!("{}/{}: {what}", hf.repo, hf.file));
        let (owner, name) = hf
            .repo
            .split_once('/')
            .ok_or_else(|| wrong("the repository is not owner/name".into()))?;
        let client = HFClientSync::new().map_err(|e| wrong(e.to_string()))?;
        let path = client
            .model(owner, name)
            .download_file()
            .filename(hf.file.clone())
            .maybe_revision(hf.revision.clone())
            .send()
            .map_err(|e| wrong(e.to_string()))?;
        Self::load_path(&path, device)
    }

    fn load_path(path: &Path, device: &Device) -> Result<Self> {
        let wrong = |what: String| Error::Weights(format!("{}: {what}", path.display()));
        let bytes = std::fs::read(path).map_err(|e| wrong(e.to_string()))?;
        let (_, metadata) = SafeTensors::read_metadata(&bytes).map_err(|e| wrong(e.to_string()))?;
        let config = metadata
            .metadata()
            .as_ref()
            .and_then(|m| m.get("config"))
            .ok_or_else(|| wrong("no a.0 config in the metadata".into()))?;
        let config: Config = serde_json::from_str(config).map_err(|e| wrong(e.to_string()))?;
        let patch = config.toto.patch_size;
        if config.logit_every == 0 || !patch.is_multiple_of(config.logit_every) {
            return Err(wrong(format!(
                "logit_every {} does not divide the patch size {patch}",
                config.logit_every
            )));
        }
        let build = || {
            let vb = VarBuilder::from_buffered_safetensors(bytes, DType::F32, device)?;
            Self::build(config, vb, device)
        };
        build().map_err(|e: candle_core::Error| wrong(e.to_string()))
    }

    fn build(config: Config, vb: VarBuilder, device: &Device) -> candle_core::Result<Self> {
        let (d, patch) = (config.toto.d_model, config.toto.patch_size);
        Ok(Self {
            toto: Toto::load(config.toto, vb.pp("toto"))?,
            pool_norm: layer_norm(d, LAYER_NORM_EPS, vb.pp("pool.norm"))?,
            pool_score: linear(d, 1, vb.pp("pool.score"))?,
            norm: layer_norm(d, LAYER_NORM_EPS, vb.pp("norm"))?,
            head: linear(d, patch / config.logit_every, vb.pp("head"))?,
            name: config.name,
            clip: config.clip,
            logit_every: config.logit_every,
            patch,
            device: device.clone(),
        })
    }

    fn logits(&self, series: &Series) -> candle_core::Result<Vec<f32>> {
        let (c, p) = (series.channels().len(), self.patch);
        let s = series.steps().div_ceil(p);
        let pad = s * p - series.steps();
        let (patches, valid) = self.patches(series, s, pad);
        let patches = Tensor::from_vec(patches, (c, s, 2 * p), &self.device)?;
        let states = self.toto.forward(&patches, &valid)?;
        let pooled = self.pool(&states, &valid)?;
        let blocks = self.head.forward(&self.norm.forward(&pooled)?)?;
        let blocks = blocks.flatten_all()?.to_vec1::<f32>()?;
        Ok((pad..s * p)
            .map(|step| blocks[step / self.logit_every])
            .collect())
    }

    /// Toto's input, left-padded by `pad` steps to `s` patches: per channel and patch the scaled
    /// values, then the missing flags; and per channel and patch whether it has any data.
    fn patches(&self, series: &Series, s: usize, pad: usize) -> (Vec<f32>, Vec<bool>) {
        let (c, p) = (series.channels().len(), self.patch);
        let mut patches = vec![0.0; c * s * 2 * p];
        let mut valid = vec![false; c * s];
        for (channel, values) in series.channels().iter().enumerate() {
            let (center, spread) = robust_scale(values);
            for step in 0..s * p {
                let row = channel * s + step / p;
                let at = row * 2 * p + step % p;
                match step.checked_sub(pad).map(|i| values[i]) {
                    Some(x) if x.is_finite() => {
                        patches[at] = ((x - center) / spread).clamp(-self.clip, self.clip);
                        valid[row] = true;
                    }
                    _ => patches[at + p] = 1.0,
                }
            }
        }
        (patches, valid)
    }

    /// One vector per patch, [C, S, d] -> [S, d]: a softmax over the channels with data there (over
    /// all channels where none has any).
    fn pool(&self, states: &Tensor, valid: &[bool]) -> candle_core::Result<Tensor> {
        let (c, s, _) = states.dims3()?;
        let states = self.pool_norm.forward(states)?;
        let any: Vec<bool> = (0..s).map(|i| (0..c).any(|j| valid[j * s + i])).collect();
        let mask = valid
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if v || !any[i % s] {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            })
            .collect();
        let mask = Tensor::from_vec::<_, f32>(mask, (c, s, 1), &self.device)?;
        let weights = ops::softmax(&(self.pool_score.forward(&states)? + mask)?, 0)?;
        states.broadcast_mul(&weights)?.sum(0)
    }
}

impl AnomalyDetector for A0 {
    fn name(&self) -> &str {
        &self.name
    }

    fn detect(&self, series: &Series) -> Result<Scores> {
        let logits = self.logits(series).map_err(Error::model)?;
        Ok(Scores { logits })
    }
}
