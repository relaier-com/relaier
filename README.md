# relaier

relaier builds time series models that are small and reliable enough to be used in decision critical systems.

## models

*a.0*: a multivariate time series anomaly detection foundation model [[huggingface]](https://huggingface.co/relaier/a.0)

## Use from Rust

```toml
# in Cargo.toml

[dependencies]
relaier = { git = "https://github.com/relaier-com/relaier.git" }
```

```rust
use relaier::a_0::{A0, Device};
use relaier::{AnomalyDetector, HfRef, Result, Series, Weights};

fn main() -> Result<()> {
    // 10 channels with 100 steps each
    let series = Series::new(vec![vec![0.0; 100]; 10])?;

    let weights = Weights::Hf(HfRef {
        repo: "relaier/a.0".into(),
        file: "a_0-v1.safetensors".into(),
        revision: None,
    });
    let model = A0::load(&weights, &Device::Cpu)?;
    let scores = model.detect(&series)?;
    println!("{:?}", scores.logits);
    Ok(())
}
```

## Use from Python

```toml
# in pyproject.toml

dependencies = [
    "relaier@git+https://github.com/relaier-com/relaier"
]
```

```python
from relaier import A0
import numpy as np

series = np.random.rand(10, 100)  # [channels, steps]

model = A0.from_hf("relaier/a.0", "a_0-v1.safetensors")
model.detect(series=series)
```

## License

Apache-2.0, see [LICENSE](LICENSE). That covers the whole project, including the port of Datadog's
Toto 2.0 (itself Apache-2.0) in `crates/a_0/src/toto.rs`.
