"""The relaier models from Rust. So far ``A0``, which says where a time series is anomalous."""

from os import PathLike
from typing import Literal

import numpy as np
import numpy.typing as npt

class A0:
    """The a.0 v1 model: one anomaly logit per time step, over all channels together."""

    def __init__(self, path: str | PathLike[str], device: Literal["cpu", "metal"] = "cpu") -> None:
        """Load a file written by ``python -m justin.a_0.export``. ``"metal"`` needs the ``metal`` feature."""

    @property
    def name(self) -> str:
        """The model's name and version, e.g. ``a_0-v1``."""

    def detect(self, series: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """One logit per step of ``series``: ``[channels, steps]``, or ``[steps]`` for one channel,
        oldest step first. NaN and infinity mean "no data"."""

    def probabilities(self, series: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """``detect`` through a sigmoid: 0 to 1, but only as calibrated as the model is."""
