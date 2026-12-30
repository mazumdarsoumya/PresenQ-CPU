"""Level contrast, the sound quality measure of the gates."""
from __future__ import annotations

import numpy as np


def quality(y: np.ndarray, sr: int = 16000) -> float:
    """Level contrast of the sound in dB. High for clean speech with pauses, low when noise fills the pauses."""
    n = int(0.025 * sr)
    k = y.size // n
    db = 10 * np.log10((y[: k * n].reshape(k, n).astype(float) ** 2).mean(1) + 1e-10)
    lo, hi = np.percentile(db, [10, 95])
    return float(hi - lo)
