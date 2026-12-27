# relaier

The relaier models from Rust. So far: **a.0 v1**, which says *where* a time series is anomalous.

## a.0 v1

One anomaly logit per time step, over all channels of the series together.

Each channel is scaled by its median and a robust spread over the whole series, clipped, and cut
into 32-step patches; series are left-padded so the last patch ends at the last step. The patches
are encoded by a fine-tuned Toto 2.0 4M (Datadog, Apache-2.0; LoRA merged into its weights) running
on [candle](https://github.com/huggingface/candle), a softmax over the channels gives one vector per
patch, and the head emits the logits. Not strictly causal: the scale comes from the whole series, and
a step sees the rest of its patch.

The weights are on the Hugging Face Hub at [relaier/a.0](https://huggingface.co/relaier/a.0)
(`a_0-v1.safetensors`, about 14 MB). The model runs on the CPU, on Apple GPUs with the `metal`
feature, or on NVIDIA GPUs with the `cuda` feature (needs the CUDA toolkit to build). Pick a device
by name: `"cpu"`, `"metal"`, `"cuda"`, or `"cuda:1"` for the second GPU.

## Use from Rust

```rust
use relaier::a_0::{A0, Device};
use relaier::{AnomalyDetector, HfRef, Series, Weights};

let hf = HfRef { repo: "relaier/a.0".into(), file: "a_0-v1.safetensors".into(), revision: None };
let model = A0::load(&Weights::Hf(hf), &Device::Cpu)?;
let scores = model.detect(&Series::new(vec![vec![0.0; 1024]])?)?;
// scores.logits: one logit per step, oldest step first
```

A local file works too: `A0::load(&Weights::Path("a_0-v1.safetensors".into()), &Device::Cpu)?`.

## Use from Python

Build the module from the repository root with `maturin develop --release` (or `pip install .`).
Requires Python 3.11 or newer and numpy.

```python
from relaier import A0

model = A0.from_hf("relaier/a.0", "a_0-v1.safetensors")  # https://huggingface.co/relaier/a.0
# or a local file: A0("a_0-v1.safetensors"); GPUs: device="metal", "cuda", "cuda:1"
logits = model.detect(series)  # [channels, steps] or [steps] -> [steps] of logits
probs = model.probabilities(series)  # the logits through a sigmoid
model.name  # e.g. "a_0-v1"
```

NaN and infinity in a series mean "no data".

## License

Apache-2.0 — see [LICENSE](LICENSE). That covers the whole project, including the port of Datadog's
Toto 2.0 (itself Apache-2.0) in `crates/a_0/src/toto.rs`.
