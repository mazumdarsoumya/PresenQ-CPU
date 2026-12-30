"""Macro F1, calibration error and bootstrap intervals over actors."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss, matthews_corrcoef

from presenq_cpu.utils.ravdess import LABELS


def ece(y, p, bins: int = 10) -> float:
    c = p.max(1)
    hit = LABELS[p.argmax(1)] == y
    b = np.minimum((c * bins).astype(int), bins - 1)
    return float(sum(abs(hit[b == i].mean() - c[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def _f1_from_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    d = cm.sum(-1) + cm.sum(-2)
    return np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0).mean(-1)


def score(res, cfg, seed: int):
    y, g, actors = res["y"], res["actor"], np.unique(res["actor"])
    idx = np.random.default_rng(seed).integers(0, len(actors), (cfg["bootstrap"], len(actors)))
    table, per_actor = [], {}
    for name, yp in res["pred"].items():
        cms = np.stack([confusion_matrix(y[g == a], yp[g == a], labels=LABELS) for a in actors])
        per_actor[name] = _f1_from_cm(cms)
        lo, hi = np.percentile(_f1_from_cm(cms[idx].sum(1)), [2.5, 97.5])
        row = {"system": name, "n_clips": len(y), "n_actors": len(actors),
               "macro_f1": f1_score(y, yp, average="macro", labels=LABELS, zero_division=0), "ci_low": lo, "ci_high": hi,
               "accuracy": accuracy_score(y, yp), "balanced_accuracy": balanced_accuracy_score(y, yp),
               "mcc": matthews_corrcoef(y, yp), "actor_f1_sd": per_actor[name].std(ddof=1)}
        if name in res["prob"]:
            p = res["prob"][name]
            row.update(log_loss=log_loss(y, p, labels=LABELS), brier=float(((p - np.eye(8)[y - 1]) ** 2).sum(1).mean()),
                       ece=ece(y, p))
        table.append(row)
    return table, per_actor
