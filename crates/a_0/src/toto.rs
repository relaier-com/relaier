//! The encoder of Toto 2.0 (Datadog, Apache-2.0), as `justin/model/toto.py` has it, without Toto's
//! own input scaling (a.0 scales the series itself).
//!
//! Upstream layers are unit-scaled; at inference that reduces to constant multipliers: a hidden
//! linear layer multiplies its output (bias included) by `1/sqrt(fan_in)`, a residual add computes
//! `(tau * branch + skip) / sqrt(1 + tau^2)`, the patch embedding's SiLU is scaled by
//! [`SILU_SCALE`], and attention logits use `1/qk_dim`. Tensors are [C, S, d]: time attention is
//! causal along the patches S within each channel, variate attention runs along the channels C
//! within each patch.

use candle_core::{D, Device, Module, Result, Tensor, bail};
use candle_nn::ops::softmax_last_dim;
use candle_nn::{Linear, VarBuilder, linear_b};
use serde::Deserialize;

/// Forward scale of unit_scaling's SiLU at mult=1: `exp(0.8 * ln(sqrt(2 / (1 - 1/pi))) + 0.2 * ln 2)`.
const SILU_SCALE: f64 = 1.766782948312328;
/// xPos scale base of the rotary embedding.
const XPOS_SCALE_BASE: f32 = 256.0;
/// Rotary base frequency.
const ROPE_BASE: f32 = 10000.0;

/// The fields of a Toto 2.0 `config.json` that shape the encoder.
#[derive(Debug, Clone, Deserialize)]
pub struct TotoConfig {
    /// Width of the token states.
    pub d_model: usize,
    /// Hidden width of the gated feed-forward layer.
    pub d_ff: usize,
    /// Attention heads.
    pub num_heads: usize,
    /// Layers in the stack.
    pub num_layers: usize,
    /// Steps per patch.
    #[serde(default = "default_patch")]
    pub patch_size: usize,
    /// Layers per group (0: all layers form one group).
    #[serde(default)]
    pub layer_group_size: usize,
    /// Variate-attention layers per group.
    #[serde(default = "default_one")]
    pub num_variate_layers_per_group: usize,
    /// Whether a group's variate layers come first.
    #[serde(default)]
    pub variate_layer_first: bool,
    /// Query and key width per head.
    #[serde(default = "default_head")]
    pub qk_dim: usize,
    /// Value width per head.
    #[serde(default = "default_head")]
    pub v_dim: usize,
    /// Key/value groups; grouped-query attention is not used by the released checkpoints.
    #[serde(default)]
    pub num_groups: Option<usize>,
    /// RMS norm epsilon.
    #[serde(default = "default_norm_eps")]
    pub norm_eps: f64,
    /// Whether the attention projections have biases.
    #[serde(default = "default_true")]
    pub attn_bias: bool,
    /// Whether the feed-forward layers have biases.
    #[serde(default)]
    pub mlp_bias: bool,
    /// Whether queries are scaled per dimension by a learned softplus.
    #[serde(default = "default_true")]
    pub per_dim_scale: bool,
    /// Whether the rotary embedding uses xPos scaling.
    #[serde(default = "default_true")]
    pub use_xpos: bool,
    /// Query/key norm; not used by the released checkpoints.
    #[serde(default)]
    pub qk_norm: bool,
    /// Norm weights; not used by the released checkpoints.
    #[serde(default)]
    pub norm_include_weight: bool,
}

/// Default steps per patch.
fn default_patch() -> usize {
    32
}
/// Default for counts of one.
fn default_one() -> usize {
    1
}
/// Default width per head.
fn default_head() -> usize {
    64
}
/// Default RMS norm epsilon.
fn default_norm_eps() -> f64 {
    1e-4
}
/// Default for flags that are on.
fn default_true() -> bool {
    true
}

impl TotoConfig {
    /// Refuse what the released checkpoints do not use.
    pub fn validate(&self) -> Result<()> {
        if self.qk_norm || self.norm_include_weight {
            bail!("qk_norm and norm weights are not used by released Toto 2.0");
        }
        if self
            .num_groups
            .is_some_and(|groups| groups != self.num_heads)
        {
            bail!("grouped-query attention is not used by released Toto 2.0");
        }
        if !self.num_layers.is_multiple_of(self.group_size()) {
            bail!("num_layers must be divisible by layer_group_size");
        }
        if !self.qk_dim.is_multiple_of(4) {
            bail!("qk_dim must be divisible by 4");
        }
        Ok(())
    }

    /// Layers per group (the whole stack when the config says 0).
    fn group_size(&self) -> usize {
        if self.layer_group_size == 0 {
            self.num_layers
        } else {
            self.layer_group_size
        }
    }

    /// Whether layer `index` attends across variates (else along time).
    pub fn is_variate_layer(&self, index: usize) -> bool {
        let size = self.group_size();
        let position = index % size;
        if self.variate_layer_first {
            position < self.num_variate_layers_per_group
        } else {
            position >= size - self.num_variate_layers_per_group
        }
    }
}

/// A unit-scaled linear layer: `nn.Linear` whose output (bias included) is multiplied by
/// `1/sqrt(in_features)`.
struct ScaledLinear {
    /// The plain layer.
    linear: Linear,
    /// `1/sqrt(in_features)`.
    scale: f64,
}

impl ScaledLinear {
    fn load(input: usize, output: usize, bias: bool, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            linear: linear_b(input, output, bias, vb)?,
            scale: (input as f64).powf(-0.5),
        })
    }

    /// `linear(x) / sqrt(in_features)`.
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        self.linear.forward(x)? * self.scale
    }
}

/// `(tau * branch + skip) / sqrt(1 + tau^2)`.
fn residual_add(branch: &Tensor, skip: &Tensor, tau: f64) -> Result<Tensor> {
    let denominator = (1.0 + tau * tau).sqrt();
    (branch * (tau / denominator))? + (skip / denominator)?
}

/// RMS norm without a weight: `x / sqrt(mean(x^2) + eps)`.
fn rms_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let rms = (x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?;
    x.broadcast_div(&rms)
}

/// One layer's attention: packed in-projection, per-dimension query scale, rotary (time layers).
struct Attention {
    /// Queries, keys and values, packed.
    in_proj: ScaledLinear,
    /// Back to the model width.
    out_proj: ScaledLinear,
    /// `softplus(per_dim_scale) / ln 2`, [qk_dim], when the config uses it.
    query_scale: Option<Tensor>,
    /// Attention heads.
    heads: usize,
    /// Query and key width per head.
    qk_dim: usize,
    /// Value width per head.
    v_dim: usize,
}

impl Attention {
    /// x [rows, seq, d], additive `mask` [rows, 1, seq, seq], `rope` the (cos, sin, xpos scale)
    /// tables [seq, qk_dim / 2] of a time layer.
    fn forward(&self, x: &Tensor, mask: &Tensor, rope: Option<&Rope>) -> Result<Tensor> {
        let (rows, seq, _) = x.dims3()?;
        let (h, qk, v) = (self.heads, self.qk_dim, self.v_dim);
        let packed = self.in_proj.forward(x)?;
        let split = |start: usize, width: usize| -> Result<Tensor> {
            packed
                .narrow(D::Minus1, start, h * width)?
                .reshape((rows, seq, h, width))?
                .transpose(1, 2)?
                .contiguous()
        };
        let mut q = split(0, qk)?;
        let mut k = split(h * qk, qk)?;
        let values = split(2 * h * qk, v)?;
        if let Some(scale) = &self.query_scale {
            q = q.broadcast_mul(scale)?;
        }
        if let Some(rope) = rope {
            q = rope.apply(&q, 1.0)?;
            k = rope.apply(&k, -1.0)?;
        }
        let scores = (q.matmul(&k.t()?.contiguous()?)? * (1.0 / qk as f64))?;
        let out = softmax_last_dim(&scores.broadcast_add(mask)?)?.matmul(&values)?;
        let merged = out.transpose(1, 2)?.reshape((rows, seq, h * v))?;
        self.out_proj.forward(&merged)
    }
}

/// Rotary tables with xPos scaling for the first half of each query/key head.
struct Rope {
    /// cos of the angles, [seq, half] (each frequency twice, interleaved).
    cos: Tensor,
    /// sin of the angles, [seq, half].
    sin: Tensor,
    /// xPos scale per position and dimension, [seq, half] (ones without xPos).
    scale: Tensor,
    /// Width the rotation covers (half of qk_dim).
    width: usize,
}

impl Rope {
    /// Tables for `seq` positions 0..seq of a head of width `qk_dim`.
    fn new(seq: usize, qk_dim: usize, xpos: bool, device: &Device) -> Result<Self> {
        let width = qk_dim / 2;
        let pairs = width / 2;
        let mut cos = vec![0f32; seq * width];
        let mut sin = vec![0f32; seq * width];
        let mut scale = vec![1f32; seq * width];
        let middle = (seq / 2) as f32;
        for position in 0..seq {
            let power = (position as f32 - middle) / XPOS_SCALE_BASE;
            for pair in 0..pairs {
                let index = (2 * pair) as f32;
                let theta = 1.0 / ROPE_BASE.powf(index / width as f32);
                let angle = position as f32 * theta;
                let base = (index + 0.4 * width as f32) / (1.4 * width as f32);
                for slot in [2 * pair, 2 * pair + 1] {
                    cos[position * width + slot] = angle.cos();
                    sin[position * width + slot] = angle.sin();
                    if xpos {
                        scale[position * width + slot] = base.powf(power);
                    }
                }
            }
        }
        let table = |values: Vec<f32>| -> Result<Tensor> {
            Tensor::from_vec(values, (seq, width), &Device::Cpu)?.to_device(device)
        };
        Ok(Self {
            cos: table(cos)?,
            sin: table(sin)?,
            scale: table(scale)?,
            width,
        })
    }

    /// Rotate the first `width` dimensions of x [rows, heads, seq, qk_dim] (pairs interleaved) and
    /// multiply them by the xPos scale to the power `exponent`.
    fn apply(&self, x: &Tensor, exponent: f64) -> Result<Tensor> {
        let (rows, heads, seq, qk) = x.dims4()?;
        let head = x.narrow(D::Minus1, 0, self.width)?;
        let rest = x.narrow(D::Minus1, self.width, qk - self.width)?;
        let pairs = head.reshape((rows, heads, seq, self.width / 2, 2))?;
        let even = pairs.narrow(D::Minus1, 0, 1)?;
        let odd = pairs.narrow(D::Minus1, 1, 1)?;
        let rotated = Tensor::cat(&[&odd.neg()?, &even], D::Minus1)?
            .reshape((rows, heads, seq, self.width))?;
        let scale = self.scale.powf(exponent)?;
        let turned = (head.broadcast_mul(&self.cos)? + rotated.broadcast_mul(&self.sin)?)?
            .broadcast_mul(&scale)?;
        Tensor::cat(&[&turned, &rest], D::Minus1)
    }
}

/// The gated feed-forward layer: `fc2(gate * silu(value))`, gate and value the halves of `fc1`.
struct FeedForward {
    /// Into the gate and the value, packed.
    fc1: ScaledLinear,
    /// Back to the model width.
    fc2: ScaledLinear,
}

/// One layer: attention (along time or across variates) and the feed-forward layer, both pre-norm
/// with unit-scaled residual adds.
struct Layer {
    /// The layer's attention.
    attention: Attention,
    /// The layer's feed-forward part.
    ffn: FeedForward,
    /// Residual weight of the attention branch.
    attn_tau: f64,
    /// Residual weight of the feed-forward branch.
    mlp_tau: f64,
    /// Whether the layer attends across variates.
    variate: bool,
}

impl Layer {
    /// x [rows, seq, d] -> [rows, seq, d].
    fn forward(&self, x: &Tensor, mask: &Tensor, rope: Option<&Rope>, eps: f64) -> Result<Tensor> {
        let attended = self.attention.forward(&rms_norm(x, eps)?, mask, rope)?;
        let x = residual_add(&attended, x, self.attn_tau)?;
        let hidden = self.ffn.fc1.forward(&rms_norm(&x, eps)?)?;
        let half = hidden.dim(D::Minus1)? / 2;
        let gate = hidden.narrow(D::Minus1, 0, half)?;
        let value = hidden.narrow(D::Minus1, half, half)?;
        let out = self.ffn.fc2.forward(&(gate * value.silu()?)?)?;
        residual_add(&out, &x, self.mlp_tau)
    }
}

/// The Toto 2.0 encoder: patches -> per-(channel, patch) states.
pub struct Toto {
    config: TotoConfig,
    /// Patch embedding, first layer.
    linear1: ScaledLinear,
    /// Patch embedding, second layer.
    linear2: ScaledLinear,
    /// Patch embedding, skip connection.
    skip: ScaledLinear,
    layers: Vec<Layer>,
}

impl Toto {
    /// Tensor names as in the released `model.safetensors`.
    pub fn load(config: TotoConfig, vb: VarBuilder) -> Result<Self> {
        config.validate()?;
        let (d, h) = (config.d_model, config.num_heads);
        let layers = (0..config.num_layers)
            .map(|i| {
                let vb = vb.pp("transformer.layers").pp(i);
                let (attn, ffn) = (vb.pp("attn"), vb.pp("ffn"));
                let query_scale = if config.per_dim_scale {
                    let raw = attn.get(config.qk_dim, "_pds.per_dim_scale")?;
                    // softplus(x) / ln 2, as PyTorch computes softplus (linear above 20)
                    let soft = raw
                        .gt(20.0)?
                        .where_cond(&raw, &(raw.exp()? + 1.0)?.log()?)?;
                    Some((soft / std::f64::consts::LN_2)?)
                } else {
                    None
                };
                let packed = (2 * config.qk_dim + config.v_dim) * h;
                let tau = |name: &str| -> Result<f64> {
                    Ok(f64::from(vb.get((), name)?.to_scalar::<f32>()?))
                };
                Ok(Layer {
                    attention: Attention {
                        in_proj: ScaledLinear::load(
                            d,
                            packed,
                            config.attn_bias,
                            attn.pp("in_proj"),
                        )?,
                        out_proj: ScaledLinear::load(
                            config.v_dim * h,
                            d,
                            config.attn_bias,
                            attn.pp("out_proj"),
                        )?,
                        query_scale,
                        heads: h,
                        qk_dim: config.qk_dim,
                        v_dim: config.v_dim,
                    },
                    ffn: FeedForward {
                        fc1: ScaledLinear::load(
                            d,
                            2 * config.d_ff,
                            config.mlp_bias,
                            ffn.pp("fc1"),
                        )?,
                        fc2: ScaledLinear::load(config.d_ff, d, config.mlp_bias, ffn.pp("fc2"))?,
                    },
                    attn_tau: tau("attn_tau")?,
                    mlp_tau: tau("mlp_tau")?,
                    variate: config.is_variate_layer(i),
                })
            })
            .collect::<Result<_>>()?;
        let embed = vb.pp("patch_proj");
        let input = 2 * config.patch_size;
        Ok(Self {
            linear1: ScaledLinear::load(input, 4 * d, true, embed.pp("linear1"))?,
            linear2: ScaledLinear::load(4 * d, d, true, embed.pp("linear2"))?,
            skip: ScaledLinear::load(input, d, true, embed.pp("skip_proj"))?,
            layers,
            config,
        })
    }

    /// `patches` [C, S, 2 * patch_size]: each patch's scaled values, then its missing flags.
    /// `valid` (C * S, channel by channel): whether the patch has any data. Returns [C, S, d].
    pub fn forward(&self, patches: &Tensor, valid: &[bool]) -> Result<Tensor> {
        let (c, s, _) = patches.dims3()?;
        let hidden = (self.linear1.forward(patches)?.silu()? * SILU_SCALE)?;
        let mut x = residual_add(
            &self.linear2.forward(&hidden)?,
            &self.skip.forward(patches)?,
            1.0,
        )?;
        let device = patches.device();
        let time_mask = mask(c, s, device, |row, i, j| {
            j <= i && valid[row * s + i] == valid[row * s + j]
        })?;
        let variate_mask = mask(s, c, device, |patch, i, j| {
            valid[i * s + patch] == valid[j * s + patch]
        })?;
        let rope = Rope::new(s, self.config.qk_dim, self.config.use_xpos, device)?;
        let eps = self.config.norm_eps;
        for layer in &self.layers {
            x = if layer.variate {
                let by_patch = x.transpose(0, 1)?.contiguous()?;
                layer
                    .forward(&by_patch, &variate_mask, None, eps)?
                    .transpose(0, 1)?
                    .contiguous()?
            } else {
                layer.forward(&x, &time_mask, Some(&rope), eps)?
            };
        }
        rms_norm(&x, eps)
    }
}

/// Additive attention mask [rows, 1, n, n]: 0 where `allowed(row, query, key)`, else `f32::MIN`.
/// Patches without data attend only to each other, and so do patches with data.
fn mask(
    rows: usize,
    n: usize,
    device: &Device,
    allowed: impl Fn(usize, usize, usize) -> bool,
) -> Result<Tensor> {
    let mut values = Vec::with_capacity(rows * n * n);
    for row in 0..rows {
        for i in 0..n {
            values.extend((0..n).map(|j| if allowed(row, i, j) { 0.0 } else { f32::MIN }));
        }
    }
    Tensor::from_vec(values, (rows, 1, n, n), device)
}
