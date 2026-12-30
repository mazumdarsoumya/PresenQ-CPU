"""RAVDESS file names and the eight emotion codes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

EMOTIONS = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]


def parse_name(name: str) -> dict:
    parts = [int(x) for x in Path(name).stem.split("-")]
    if len(parts) != 7:
        raise ValueError(f"not a RAVDESS name: {name}")
    keys = ("modality", "channel", "emotion", "intensity", "statement", "repetition", "actor")
    d = dict(zip(keys, parts))
    if not (1 <= d["actor"] <= 24 and 1 <= d["emotion"] <= 8):
        raise ValueError(f"code out of range: {name}")
    d["clip"] = "-".join(Path(name).stem.split("-")[1:])     # the same for audio (03-) and video (01-)
    return d


LABELS = np.arange(1, 9)
