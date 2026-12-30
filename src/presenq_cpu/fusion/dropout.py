"""Modality dropout for early fusion."""
from __future__ import annotations

import numpy as np


def dropout_rows(A, V):
    """The rows three times: complete, audio at its mean, video at its mean."""
    n = len(A)
    return np.vstack([np.hstack([A, V]), np.hstack([np.tile(A.mean(0), (n, 1)), V]), np.hstack([A, np.tile(V.mean(0), (n, 1))])])
