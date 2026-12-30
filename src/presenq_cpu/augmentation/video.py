"""Blurred and darkened video frames."""
from __future__ import annotations

import numpy as np


def degrade(img, kind: str, rng):
    import cv2
    if kind == "blur":
        return cv2.GaussianBlur(img, (0, 0), 8)
    return np.clip(img * np.float32(0.1) + 5 * rng.standard_normal(img.shape, np.float32), 0, 255).astype(np.uint8)
