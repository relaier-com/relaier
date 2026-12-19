# relaier

Time series anomaly detection in Rust, with Python bindings.

## Models

- [a.0](https://huggingface.co/relaier/a.0): scores how anomalous each time step of a single- or multi-channel time series is.

## Python

```sh
pip install git+https://github.com/relaier-com/relaier
```

```python
from relaier import A0

model = A0.from_hf("relaier/a.0", "a_0-v1.safetensors")
scores = model.probabilities(series)  # [channels, steps] -> [steps]
```

## Rust

```toml
[dependencies]
relaier = { git = "https://github.com/relaier-com/relaier" }
```

```rust
use relaier::a_0::{A0, Device};
use relaier::{AnomalyDetector, HfRef, Series, Weights};

let weights = Weights::Hf(HfRef {
    repo: "relaier/a.0".into(),
    file: "a_0-v1.safetensors".into(),
    revision: None,
});
let model = A0::load(&weights, &Device::Cpu)?;
let scores = model.detect(&Series::new(channels)?)?.probabilities();
```

## GPU

Build with the `metal` or `cuda` feature and load the model onto that device.

## License

MIT. The encoder is a port of Datadog's Toto 2.0 (Apache-2.0).
