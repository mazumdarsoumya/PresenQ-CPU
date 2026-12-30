"""Exact paired sign-flip test with Holm correction."""
from __future__ import annotations

import numpy as np


def sign_flip_p(d: np.ndarray) -> float:
    """Exact two-sided paired sign-flip test on per-actor differences."""
    n = len(d)
    signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    return float((np.abs(signs @ d) >= abs(d.sum()) - 1e-12).mean())


def compare(per_actor, pairs):
    out = [{"a": a, "b": b, "mean_diff": float((per_actor[a] - per_actor[b]).mean()),
            "cohen_dz": float((per_actor[a] - per_actor[b]).mean() / (per_actor[a] - per_actor[b]).std(ddof=1)),
            "actors_better": int((per_actor[a] > per_actor[b]).sum()), "p": sign_flip_p(per_actor[a] - per_actor[b])}
           for a, b in pairs]
    running = 0.0
    for rank, row in enumerate(sorted(out, key=lambda r: r["p"])):
        running = max(running, min(1.0, row["p"] * (len(out) - rank)))
        row["p_holm"] = running
    return out
