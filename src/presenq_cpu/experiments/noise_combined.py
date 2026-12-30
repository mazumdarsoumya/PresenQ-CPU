"""Protocol amendment 8: noisy training together with modality dropout. Development actors only.

python -m presenq_cpu.experiments.noise_combined features --sound DIR --demand DIR --work DIR
python -m presenq_cpu.experiments.noise_combined run      --cache PIPELINE_CACHE --work DIR --out results/development/noise_combined
`--work` must already hold audio_versions.pkl of presenq_cpu.noise_aware.
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.experiments import features as ft
from presenq_cpu.experiments import noise_aware as na
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.fusion.dropout import dropout_rows
from presenq_cpu.utils.paths import ROOT

CONFIG = ROOT / "configs/experiments/noise_combined.json"
SYSTEMS = ("visual", "early_clean", "early_noisy", "early_dropout", "early_combined", "control_clean_x3", "control_noisy_x3")
PLANNED = [("new", "early_combined", "visual"), ("new", "early_combined", "early_noisy"), ("clean", "early_combined", "early_noisy"), ("clean", "early_combined", "early_clean")]
EXPLORATORY = [("clean", "early_combined", "early_dropout"), ("clean", "early_dropout", "early_clean"), ("clean", "early_dropout", "control_clean_x3"), ("clean", "early_combined", "control_noisy_x3"), ("new", "early_combined", "control_noisy_x3"),
               ("new", "early_noisy", "visual"), ("new", "early_combined", "early_dropout"), ("old", "early_combined", "early_noisy"), ("missing_audio", "early_combined", "early_noisy"), ("missing_visual", "early_combined", "early_noisy")]


def clip_features(job):
    clip, y, cfg = job
    return clip, {f"{n}_{s}": ft.audio_features(na.mix(y, na.NOISE[n], s, na.rng_for(clip, f"test{n}{s}", cfg["seed"]))) for n in cfg["test_noise"] for s in cfg["test_snr_db"]}


def cmd_features(a):
    cfg = json.loads(CONFIG.read_text())
    jobs = [(c, z[c], cfg) for p in sorted(Path(a.sound).glob("*.npz")) for z in [np.load(p)] for c in z.files]
    with ProcessPoolExecutor(4, initializer=na._init, initargs=(a.demand, cfg)) as ex:
        res = dict(ex.map(clip_features, jobs, chunksize=12))
    (Path(a.work) / "audio_new_noise.pkl").write_bytes(pickle.dumps(res))
    print(len(res), "clips")


def fold_job(job):
    k, tr, te, d, cfg = job
    A, Xv, conds = d["A"], d["Xv"], d["conds"]
    ytr, gtr, V = d["y"][tr], d["g"][tr], d["Xv"][tr]
    Ac, An, Vn = A["clean"][tr], np.vstack([A[c][tr] for c in ("clean", "train0", "train1", "train2")]), np.tile(V, (4, 1))
    clean, noisy = np.hstack([Ac, V]), np.hstack([An, Vn])
    m = {}
    for name, X in {"visual": V, "early_clean": clean, "early_noisy": noisy, "early_dropout": dropout_rows(Ac, V), "early_combined": dropout_rows(An, Vn), "control_clean_x3": np.tile(clean, (3, 1)), "control_noisy_x3": np.tile(noisy, (3, 1))}.items():
        r = len(X) // len(tr)
        m[name] = ev.fit("lr", X, np.tile(ytr, r), np.tile(gtr, r), cfg)
    out = {}
    for c in conds:
        a = np.tile(Ac.mean(0), (len(te), 1)) if c == "missing_audio" else A["clean" if c == "missing_visual" else c][te]
        v = np.tile(V.mean(0), (len(te), 1)) if c == "missing_visual" else Xv[te]
        out[c] = {s: e.predict_proba(v if s == "visual" else np.hstack([a, v])) for s, e in m.items()}
    return te, out, {"fold": k, "C": {s: float(e.best_params_["logisticregression__C"]) for s, e in m.items()}}


def cmd_run(a):
    from sklearn.metrics import confusion_matrix

    from presenq_cpu.utils.files import write_csv
    cfg, old, pcfg, out, work = json.loads(CONFIG.read_text()), json.loads(na.CONFIG.read_text()), pl.config(), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    rows = pl.load_rows(a.cache, pcfg)
    audio, new = (pickle.loads((work / f).read_bytes()) for f in ("audio_versions.pkl", "audio_new_noise.pkl"))
    y, g = np.array([r["emotion"] for r in rows]), np.array([r["actor"] for r in rows])
    assert not pl.held_out(pcfg) & set(g.tolist())
    names = ev.matrix(rows, "audio")[1]
    sets = {"clean": ["clean"], "new": na.unseen(cfg), "old": na.unseen(old), "missing_audio": ["missing_audio"], "missing_visual": ["missing_visual"]}
    conds = [c for v in sets.values() for c in v]
    d = {"y": y, "g": g, "Xv": ev.matrix(rows, "face")[0], "conds": conds,
         "A": {v: np.array([[(new if v in sets["new"] else audio)[r["clip"]][v][n] for n in names] for r in rows]) for v in ["clean", "train0", "train1", "train2", *sets["new"], *sets["old"]]}}
    pred, chosen = {c: {s: np.zeros(len(y), int) for s in SYSTEMS} for c in conds}, []
    with ProcessPoolExecutor(4) as ex:
        for te, o, ch in ex.map(fold_job, [(k, tr, te, d, pcfg) for k, (tr, te) in enumerate(ev.actor_folds(g, pcfg["outer_folds"], pcfg["seed"]))]):
            for c in conds:
                for s in SYSTEMS:
                    pred[c][s][te] = ev.LABELS[o[c][s].argmax(1)]
            chosen.append(ch)
    actors = np.unique(g)
    cms = {(c, s): np.stack([confusion_matrix(y[g == x], pred[c][s][g == x], labels=ev.LABELS) for x in actors]) for c in conds for s in SYSTEMS}
    idx = np.random.default_rng(pcfg["seed"]).integers(0, len(actors), (pcfg["bootstrap"], len(actors)))
    pooled = {k: float(ev._f1_from_cm(v.sum(0))) for k, v in cms.items()}
    per = {(k, s): np.mean([ev._f1_from_cm(cms[c, s]) for c in v], 0) for k, v in sets.items() for s in SYSTEMS}
    summary = []
    for s in SYSTEMS:
        row = {"system": s}
        for k, v in sets.items():
            b = np.mean([ev._f1_from_cm(cms[c, s][idx].sum(1)) for c in v], 0)
            row |= {k: float(np.mean([pooled[c, s] for c in v])), k + "_low": float(np.percentile(b, 2.5)), k + "_high": float(np.percentile(b, 97.5))}
        summary.append(row | {"worst_new": min(pooled[c, s] for c in sets["new"])})
    write_csv(out / "summary.csv", summary)
    write_csv(out / "macro_f1_by_condition.csv", [{"condition": c, **{s: pooled[c, s] for s in SYSTEMS}} for c in conds])
    key = lambda k, s: f"{k}: {s}"
    table = {key(k, s): v for (k, s), v in per.items()}
    for f, plan in (("planned_comparisons", PLANNED), ("exploratory_comparisons", EXPLORATORY)):
        write_csv(out / f"{f}.csv", ev.compare(table, [(key(k, x), key(k, z)) for k, x, z in plan]))
    write_csv(out / "per_actor.csv", [{"actor": int(x), **{k: float(v[i]) for k, v in table.items()}} for i, x in enumerate(actors)])
    write_csv(out / "predictions.csv", [{"condition": c, "clip": r["clip"], "actor": r["actor"], "true": r["emotion"], **{s: int(pred[c][s][i]) for s in SYSTEMS}} for c in conds for i, r in enumerate(rows)])
    from importlib.metadata import version
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "manifest.json").write_text(json.dumps({"protocol": cfg["protocol"], "git_commit": git, "platform": "development container (not Kaggle)", "created_utc": time.strftime("%FT%TZ", time.gmtime()), "config": cfg, "chosen": chosen,
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "librosa")}, "sha256": {p.name: pl.digest(p, "sha256") for p in sorted(out.glob("*.csv"))}}, indent=2) + "\n")
    for f in ("summary", "planned_comparisons", "exploratory_comparisons", "macro_f1_by_condition"):
        print((out / f"{f}.csv").read_text())
    print(*chosen, sep="\n")


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.noise_combined")
    ap.add_argument("cmd", choices=("features", "run"))
    for x in ("sound", "demand", "cache", "work", "out"):
        ap.add_argument("--" + x)
    a = ap.parse_args()
    {"features": cmd_features, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
