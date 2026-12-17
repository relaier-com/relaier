"""The Python module gives the logits of the Python model (fixtures: crates/a_0/tests/make_fixtures.py).

maturin develop --release && pytest crates/python/tests   # from the repository root
"""

from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import load_file

from relaier import A0

FIXTURES = Path(__file__).parents[2] / "a_0" / "tests" / "fixtures"
TOLERANCE = 1e-4


@pytest.fixture(scope="module")
def model() -> A0:
    return A0(FIXTURES / "tiny.safetensors")


def test_matches_the_python_model(model: A0) -> None:
    cases = load_file(FIXTURES / "tiny-cases.safetensors")
    names = [key.removesuffix(".series") for key in cases if key.endswith(".series")]
    assert len(names) == 7
    for name in names:
        logits = model.detect(cases[f"{name}.series"])
        assert logits.dtype == np.float32
        np.testing.assert_allclose(logits, cases[f"{name}.logits"], atol=TOLERANCE, err_msg=name)


def test_takes_lists_other_dtypes_and_one_channel(model: A0) -> None:
    series = np.random.default_rng(0).normal(size=(2, 40))
    expected = model.detect(series.astype(np.float32))
    np.testing.assert_array_equal(model.detect(series.tolist()), expected)
    np.testing.assert_array_equal(model.detect(series[0]), model.detect(series[:1]))
    probabilities = model.probabilities(series)
    np.testing.assert_allclose(probabilities, 1 / (1 + np.exp(-expected)), rtol=1e-6)


def test_refuses_what_it_cannot_read(model: A0) -> None:
    with pytest.raises(ValueError):
        model.detect(np.zeros((1, 0)))
    with pytest.raises(ValueError):
        model.detect(np.zeros((1, 2, 3)))
    with pytest.raises(ValueError):
        A0(FIXTURES / "tiny.safetensors", device="tpu")  # ty: ignore[invalid-argument-type]
    with pytest.raises(RuntimeError):
        A0(FIXTURES / "missing.safetensors")
