"""Feature matrices and the scaled classifiers with an actor-disjoint inner search."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from presenq_cpu.utils.ravdess import LABELS

GROUPS = {"audio": ("mfcc_", "spec_", "pros_"), "face": ("au_", "bs_", "pose_", "gaze_")}


def matrix(rows, modality: str, drop: str | None = None):
    names = sorted(n for n in rows[0][modality] if n.startswith(GROUPS[modality]))
    if drop == "temporal":
        names = [n for n in names if not n.endswith(("_dstd", "_slope"))]
    elif drop:
        names = [n for n in names if not n.startswith(drop)]
    return np.array([[r[modality][n] for n in names] for r in rows]), names


def _model(kind: str):
    if kind == "lr":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), "logisticregression__C"
    return make_pipeline(StandardScaler(), SVC(kernel="rbf")), "svc__C"


def fit(kind, X, y, g, cfg):
    model, key = _model(kind)
    inner = GroupKFold(cfg["inner_folds"])
    gs = GridSearchCV(model, {key: cfg["C_grid_" + kind]}, scoring="f1_macro", cv=inner)
    return gs.fit(X, y, groups=g)


def inner_log_loss(gs, X, y, g, cfg) -> float:
    p = cross_val_predict(gs.best_estimator_, X, y, groups=g, cv=GroupKFold(cfg["inner_folds"]), method="predict_proba")
    return log_loss(y, p, labels=LABELS)
