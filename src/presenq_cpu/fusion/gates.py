"""Weights for combining audio and visual probabilities: the quality gate and the adaptive gate."""
from __future__ import annotations

import numpy as np


def fit_gate(pa, pv, y, q):
    """Two numbers a, b of w = sigmoid(a + b (q - 20) / 10), minimising the log loss of the mixture."""
    from scipy.optimize import minimize
    i, x = np.arange(len(y)), (np.asarray(q) - 20) / 10
    A, V = pa[i, y - 1], pv[i, y - 1]

    def loss(t):
        w = 1 / (1 + np.exp(-np.clip(t[0] + t[1] * x, -30, 30)))
        return -np.log(np.maximum(w * A + (1 - w) * V, 1e-12)).mean()
    best = min((minimize(loss, s, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": 2000}) for s in ((0, 0), (0, 1), (-1, 2))), key=lambda r: r.fun)
    return best.x


def gate(t, q):
    return 1 / (1 + np.exp(-np.clip(t[0] + t[1] * (np.asarray(q) - 20) / 10, -30, 30)))


def fit_adaptive(pa, pv, y, q):
    """Weights of a logistic function of level contrast and both maximum probabilities, minimising the log loss of the mixture."""
    from scipy.optimize import minimize
    i, X = np.arange(len(y)), adaptive_inputs(pa, pv, q)
    A, V = pa[i, y - 1], pv[i, y - 1]

    def loss(t):
        w = 1 / (1 + np.exp(-np.clip(X @ t, -30, 30)))
        m = np.maximum(w * A + (1 - w) * V, 1e-12)
        return -np.log(m).mean(), -(X * ((A - V) / m * w * (1 - w))[:, None]).mean(0)
    return min((minimize(loss, s, jac=True, method="L-BFGS-B") for s in (np.zeros(4), np.array([0, 1.0, 0, 0]), np.array([0, 0, 1.0, -1.0]))), key=lambda r: r.fun).x


def adaptive_inputs(pa, pv, q):
    return np.column_stack([np.ones(len(q)), (np.asarray(q) - 20) / 10, 4 * (pa.max(1) - 0.5), 4 * (pv.max(1) - 0.5)])


def adaptive(t, pa, pv, q):
    return 1 / (1 + np.exp(-np.clip(adaptive_inputs(pa, pv, q) @ t, -30, 30)))
