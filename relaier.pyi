"""The relaier models from Rust. So far ``A0``, which says where a time series is anomalous."""

from os import PathLike

import numpy as np
import numpy.typing as npt

class A0:
    """The a.0 v1 model: one anomaly logit per time step, over all channels together."""

    def __init__(self, path: str | PathLike[str], device: str = "cpu") -> None:
        """Load a file written by ``python -m justin.a_0.export`` onto ``device``: ``"cpu"``,
        ``"metal"`` (Apple GPUs; needs the ``metal`` feature) or ``"cuda"`` (NVIDIA GPUs; needs the
        ``cuda`` feature). A GPU may carry an index, as in ``"cuda:1"``; without one it is GPU 0.

        Raises ``ValueError`` for an unknown device name, ``RuntimeError`` for a GPU that is missing
        or that this build was compiled without."""

    @staticmethod
    def from_hf(repo: str, file: str, revision: str | None = None, device: str = "cpu") -> A0:
        """Load ``file`` from the model repository ``repo`` (``"owner/name"``) on the Hugging Face
        Hub, at ``revision`` (a branch, tag or commit; default ``main``), onto ``device`` as in
        ``A0(path, device)``. Downloaded into the Hugging Face cache, or read from it when there
        already. Raises ``RuntimeError`` when the file cannot be fetched or loaded."""

    @property
    def name(self) -> str:
        """The model's name and version, e.g. ``a_0-v1``."""

    def detect(self, series: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """One logit per step of ``series``: ``[channels, steps]``, or ``[steps]`` for one channel,
        oldest step first. NaN and infinity mean "no data"."""

    def probabilities(self, series: npt.ArrayLike) -> npt.NDArray[np.float32]:
        """``detect`` through a sigmoid: 0 to 1, but only as calibrated as the model is."""
