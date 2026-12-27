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

Runs on the CPU, on Apple GPUs with the `metal` feature, or on NVIDIA GPUs with the `cuda` feature
(needs the CUDA toolkit to build). Pick a device by name: `"cpu"`, `"metal"`, `"cuda"`, or `"cuda:1"`
for the second GPU.

## Layout

- `crates/base` — the interfaces the models share: `Series`, `Scores`, `AnomalyDetector`, `Error`.
  Holds no model code and does not depend on candle.
- `crates/a_0` — the a.0 v1 model on candle: robust scaling, the Toto 2.0 encoder, pooling, head.
- `crates/python` — pyo3 bindings, built by maturin into the Python module `relaier`.
- `crates/relaier` — all models in one crate, behind `base`'s interfaces (`pub use a_0;`).

## Use from Rust

```rust
use a_0::{A0, Device};
use base::{AnomalyDetector, Series};

let model = A0::load("runs/a0/a_0-v1.safetensors", &Device::Cpu)?;
// or Device::from_device_str("metal")? with the `metal` feature, "cuda" with `cuda`
let scores = model.detect(&Series::new(vec![vec![0.0; 1024]])?)?;
// scores.logits: one logit per step, oldest step first
```

## Use from Python

Build the module from the repository root with `maturin develop --release` (or `pip install .`).
Requires Python 3.11 or newer and numpy.

```python
from relaier import A0

model = A0("runs/a0/a_0-v1.safetensors")  # or device="metal", "cuda", "cuda:1"
logits = model.detect(series)  # [channels, steps] or [steps] -> [steps] of logits
probs = model.probabilities(series)  # the logits through a sigmoid
model.name  # e.g. "a_0-v1"
```

NaN and infinity in a series mean "no data".

## Weights

An a.0 weights file is a safetensors file whose metadata carries a `config` JSON entry (the model
name, the clip, the steps per logit, and the Toto config). Tensor names follow the released Toto 2.0
`model.safetensors` under `toto.`, plus `pool.`, `norm.` and `head.`.

## Development

- `cargo test --workspace` — Rust tests, including a_0 parity tests against the checked-in fixtures.
- `pytest crates/python/tests` — Python tests (build the module first).
- Lint and type checks: `cargo fmt --all --check`,
  `cargo clippy --workspace --all-targets -- -D warnings`, `ruff format --check .`, `ruff check .`
  (line length 100, so Python reads like rustfmt), `ty check`.
- CI (`.github/workflows/ci.yml`) runs all of the above on every push and pull request.
- Python dependencies are managed with `uv` (`uv.lock`), resolving only releases at least 30 days
  old.

## License

Apache-2.0 — see [LICENSE](LICENSE). That covers the whole project, including the port of Datadog's
Toto 2.0 (itself Apache-2.0) in `crates/a_0/src/toto.rs`.
