"""Series and the Python model's logits for tests/parity.rs. Run from the repository root:

uv run python crates/a_0/tests/make_fixtures.py                         # tiny random model -> tests/fixtures
uv run python crates/a_0/tests/make_fixtures.py CHECKPOINT.pt OUT.safetensors   # cases for a trained model
"""

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from justin.a_0.export import export
from justin.a_0.toto import TotoA0, TotoA0Config
from justin.a_0.train import load
from justin.model.toto import Toto2, Toto2Config

FIXTURES = Path(__file__).parent / "fixtures"


def tiny() -> TotoA0:
    torch.manual_seed(0)
    toto = Toto2(
        Toto2Config(
            d_model=32, d_ff=48, num_heads=2, num_layers=3, patch_size=8, qk_dim=16, v_dim=16
        )
    )
    model = TotoA0(TotoA0Config(lora_rank=4, lora_alpha=8, logit_every=4), backbone=toto).eval()
    with torch.no_grad():
        # the adapters, query scales and taus must matter
        for name, value in model.state_dict().items():
            if name.endswith((".b.weight", "per_dim_scale", "_tau")):
                value.add_(torch.randn_like(value) * 0.3)
    return model


def cases(steps: int) -> dict[str, torch.Tensor]:
    """[C, T] series; ``steps`` is a whole number of patches."""
    generator = torch.Generator().manual_seed(1)
    noise = torch.randn(3, steps, generator=generator)
    out = {"one_channel": noise[:1] * 3 + 100, "three_channels": noise.cumsum(-1)}
    out["partial_patch"] = noise[:2, : steps - 5]
    out["shorter_than_a_patch"] = noise[:2, :5]
    spike = noise.clone()
    spike[1, steps // 2] = 1e5  # clipped
    out["spike"] = spike
    gaps = noise.clone()
    gaps[0, : steps // 2] = float("nan")  # starts late
    gaps[1] = float("nan")  # empty channel
    gaps[2, steps // 4 : steps // 4 + 3] = float("inf")
    gaps[:, -steps // 4 :] = float("nan")  # no channel has data
    out["gaps"] = gaps
    out["constant"] = torch.full((1, steps), 7.0)
    return out


@torch.no_grad()
def save(model: TotoA0, steps: int, output: Path) -> None:
    tensors = {}
    for name, series in cases(steps).items():
        tensors[f"{name}.series"] = series.contiguous().clone()
        tensors[f"{name}.logits"] = model(series[None])[0].contiguous()
    save_file(tensors, output)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        save(load(sys.argv[1]), 2048, Path(sys.argv[2]))
    else:
        FIXTURES.mkdir(exist_ok=True)
        model = tiny()
        export(model, FIXTURES / "tiny.safetensors", "tiny")
        save(model, 64, FIXTURES / "tiny-cases.safetensors")
