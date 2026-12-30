"""Background voices made from streams of single spoken words."""
from __future__ import annotations

import numpy as np

SEED = 20261230
TALKERS, SECONDS, LEVELS = 8, 300, (25, 15, 5)


def talkers(words: dict, seed: int = SEED, seconds: int = SECONDS, n: int = TALKERS) -> np.ndarray:
    """`n` streams of single words, each stream going from speaker to speaker, all words at equal level."""
    rng, total = np.random.default_rng(seed), np.zeros(seconds * 16000)
    for _ in range(n):
        parts, size = [], 0
        while size < total.size:
            who = sorted(words)[rng.integers(len(words))]
            for i in rng.permutation(len(words[who])):
                w = words[who][i]
                parts.append(w / np.sqrt(np.mean(w ** 2)))
                size += w.size
        total += np.concatenate(parts)[: total.size]
    return (total / np.abs(total).max() * 0.9).astype(np.float32)
