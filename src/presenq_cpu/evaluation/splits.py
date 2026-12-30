"""The held-out actors and the actor-disjoint folds."""
from __future__ import annotations

import numpy as np


def held_out_actors(seed: int, per_sex: int) -> set:
    rng = np.random.default_rng(seed)
    male, female = np.arange(1, 24, 2), np.arange(2, 25, 2)      # RAVDESS: odd = male, even = female
    return {int(a) for a in np.r_[rng.choice(male, per_sex, False), rng.choice(female, per_sex, False)]}


def actor_folds(g, k: int, seed: int):
    """Same folds as GroupKFold(k, shuffle=True, random_state=seed), which needs scikit-learn 1.6 or later."""
    u = np.random.RandomState(seed).permutation(np.unique(g))
    for part in np.array_split(u, k):
        te = np.isin(g, part)
        yield np.flatnonzero(~te), np.flatnonzero(te)
