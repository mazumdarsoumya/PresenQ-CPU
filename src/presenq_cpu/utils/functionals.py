"""Statistics that turn a time series into clip-level features."""
from __future__ import annotations

import numpy as np


def _functionals(name: str, x: np.ndarray, out: dict) -> None:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        x = np.zeros(3)
    t = np.linspace(-1, 1, x.size)
    out[name + "_mean"] = x.mean()
    out[name + "_std"] = x.std()
    out[name + "_p10"], out[name + "_p90"] = np.percentile(x, [10, 90])
    out[name + "_dstd"] = np.diff(x).std()
    out[name + "_slope"] = float((t * (x - x.mean())).sum() / (t * t).sum())
