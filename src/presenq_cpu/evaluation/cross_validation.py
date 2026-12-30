"""Nested cross-validation of the pilot and the pipeline."""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyClassifier

from presenq_cpu.classifiers.linear import fit, inner_log_loss, matrix
from presenq_cpu.evaluation.splits import actor_folds
from presenq_cpu.utils.ravdess import LABELS


def run_cv(rows, cfg, seed: int, ablations: bool = True, test_rows=None):
    """Grouped cross-validation. `test_rows` (same order as rows) replaces the scored clips' features only."""
    y = np.array([r["emotion"] for r in rows])
    g = np.array([r["actor"] for r in rows])
    conf = np.array([r["face"]["conf"] for r in rows])
    Xa, na = matrix(rows, "audio")
    Xv, nv = matrix(rows, "face")
    Xs = {"audio": Xa, "visual": Xv, "early": np.hstack([Xa, Xv])}
    Zs = Xs
    if test_rows is not None:
        Za, Zv = matrix(test_rows, "audio")[0], matrix(test_rows, "face")[0]
        Zs = {"audio": Za, "visual": Zv, "early": np.hstack([Za, Zv])}
    drops = {}
    if ablations:
        for d in cfg.get("ablate", ("mfcc_", "pros_", "au_", "pose_", "gaze_", "temporal")):
            drops["early_lr_without_" + d.strip("_")] = np.hstack([matrix(rows, "audio", d)[0], matrix(rows, "face", d)[0]])
    pred: dict = {}
    prob: dict = {}
    chosen = []

    def put(name, te, labels=None, p=None):
        if p is not None:
            prob.setdefault(name, np.zeros((len(y), 8)))[te] = p
            labels = LABELS[p.argmax(1)]
        pred.setdefault(name, np.zeros(len(y), int))[te] = labels

    for k, (tr, te) in enumerate(actor_folds(g, cfg["outer_folds"], seed)):
        assert not set(g[tr]) & set(g[te])
        put("majority", te, DummyClassifier(strategy="most_frequent").fit(Xa[tr], y[tr]).predict(Xa[te]))
        lr = {}
        for name, X in Xs.items():
            lr[name] = fit("lr", X[tr], y[tr], g[tr], cfg)
            put(name + "_lr", te, p=lr[name].predict_proba(Zs[name][te]))
            svm = fit("svm", X[tr], y[tr], g[tr], cfg)
            put(name + "_svm", te, svm.predict(Zs[name][te]))
            chosen.append({"fold": k, "system": name, "lr": lr[name].best_params_, "svm": svm.best_params_})
        pa, pv = prob["audio_lr"][te], prob["visual_lr"][te]
        put("late_mean", te, p=(pa + pv) / 2)
        wa = np.exp(-inner_log_loss(lr["audio"], Xa[tr], y[tr], g[tr], cfg))
        wv = np.exp(-inner_log_loss(lr["visual"], Xv[tr], y[tr], g[tr], cfg)) * conf[te]
        put("late_reliability", te, p=(wa * pa + wv[:, None] * pv) / (wa + wv)[:, None])
        n = Xa.shape[1]                          # missing modality: early fusion receives the training mean
        for miss, sl in (("audio", slice(0, n)), ("visual", slice(n, None))):
            X = Zs["early"][te].copy()
            X[:, sl] = Xs["early"][tr][:, sl].mean(0)
            put(f"early_lr_missing_{miss}", te, p=lr["early"].predict_proba(X))
        for name, X in drops.items():
            put(name, te, p=fit("lr", X[tr], y[tr], g[tr], cfg).predict_proba(X[te]))
    return {"y": y, "actor": g, "pred": pred, "prob": prob, "chosen": chosen, "n_audio": len(na), "n_visual": len(nv)}
