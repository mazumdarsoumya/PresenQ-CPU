"""Protocol amendment 7: noisy training and a quality-gated fusion. Development actors only.

python -m presenq_cpu.experiments.noise_aware features --sound DIR --demand DIR --cache PIPELINE_CACHE --work DIR
python -m presenq_cpu.experiments.noise_aware run      --cache PIPELINE_CACHE --work DIR --out results/development/noise_aware
`--sound` holds one NN.npz per actor with the 16 kHz sound track of every clip.
"""
from __future__ import annotations

import argparse
import json
import pickle
import subprocess
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.audio.quality import quality
from presenq_cpu.augmentation.noise import mix, reverberate, rng_for
from presenq_cpu.experiments import features as ft
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.fusion.gates import fit_gate, gate
from presenq_cpu.utils.paths import ROOT

CONFIG = ROOT / "configs/experiments/noise_aware.json"
SYSTEMS = ("visual", "audio_clean", "early_clean", "mean_clean", "reliability_clean", "gate_clean", "audio_mixed", "early_mixed", "mean_mixed", "gate_mixed", "early_dropout")
PLANNED = [("gate_mixed", "visual"), ("gate_mixed", "early_mixed"), ("early_mixed", "early_clean"), ("gate_clean", "reliability_clean")]


def conditions(cfg) -> list[str]:
    return ["clean"] + [f"{n}_{s}" for n in cfg["test_noise"] + ["white"] for s in cfg["test_snr_db"]] + ["reverb"]


def unseen(cfg) -> list[str]:
    return [f"{n}_{s}" for n in cfg["test_noise"] for s in cfg["test_snr_db"]]


NOISE: dict = {}


def load_noise(folder, cfg) -> dict:
    import io

    import soundfile as sf
    out = {}
    for name, md5 in cfg["demand"]["md5"].items():
        p = Path(folder) / f"{name}_16k.zip"
        if pl.digest(p, "md5") != md5:
            raise SystemExit(f"{name}: MD5 differs from the published Zenodo value")
        with zipfile.ZipFile(p) as z:
            y, sr = sf.read(io.BytesIO(z.read(next(m for m in z.namelist() if m.endswith(cfg["demand"]["channel"])))), dtype="float32")
        assert sr == 16000 and y.ndim == 1
        out[name] = y
    return out


def _init(folder, cfg):
    NOISE.update(load_noise(folder, cfg))


def clip_features(job):
    clip, y, cfg = job
    seed, versions = cfg["seed"], {"clean": y}
    order = rng_for(clip, "levels", seed).permutation(cfg["train_snr_db"])
    for i, (n, s) in enumerate(zip(cfg["train_noise"], order)):
        versions[f"train{i}"] = mix(y, NOISE.get(n), float(s), rng_for(clip, "train" + n, seed))
    for n in cfg["test_noise"] + ["white"]:
        for s in cfg["test_snr_db"]:
            versions[f"{n}_{s}"] = mix(y, NOISE.get(n), s, rng_for(clip, f"test{n}{s}", seed))
    versions["reverb"] = reverberate(y, cfg["reverb_t60_s"], rng_for(clip, "reverb", seed))
    return clip, {k: {**ft.audio_features(v), "quality": quality(v)} for k, v in versions.items()}


def cmd_features(a):
    cfg, work = json.loads(CONFIG.read_text()), Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    rows = pl.load_rows(a.cache, pl.config())
    ref = {r["clip"]: r["audio"] for r in rows}
    jobs = [(c, z[c], cfg) for p in sorted(Path(a.sound).glob("*.npz")) for z in [np.load(p)] for c in z.files]
    if {j[0] for j in jobs} != set(ref):
        raise SystemExit("the sound files do not match the development clips")
    with ProcessPoolExecutor(4, initializer=_init, initargs=(a.demand, cfg)) as ex:
        res = dict(ex.map(clip_features, jobs, chunksize=12))
    gap = max(abs(res[c]["clean"][k] - v) for c, f in ref.items() for k, v in f.items())
    if gap > 1e-9:
        raise SystemExit(f"clean features differ from the pipeline's by {gap}")
    (work / "audio_versions.pkl").write_bytes(pickle.dumps(res))
    y = jobs[0][1]
    t = time.perf_counter()
    for _ in range(200):
        quality(y)
    print(len(res), "clips; quality measure takes", round((time.perf_counter() - t) * 5, 3), "ms per clip")


def fold_job(job):
    from sklearn.base import clone
    k, tr, te, d, cfg = job
    y, g, Xv, conf, A, Q, conds = d["y"], d["g"], d["Xv"], d["conf"], d["A"], d["Q"], d["conds"]
    ytr, gtr, copies = y[tr], g[tr], ["clean", "train0", "train1", "train2"]
    yy, gg = np.tile(ytr, 4), np.tile(gtr, 4)
    Am = np.vstack([A[c][tr] for c in copies])
    Vm = np.tile(Xv[tr], (4, 1))
    fit = lambda X, t, gr: ev.fit("lr", X, t, gr, cfg)
    vis, ac, ec = fit(Xv[tr], ytr, gtr), fit(A["clean"][tr], ytr, gtr), fit(np.hstack([A["clean"][tr], Xv[tr]]), ytr, gtr)
    am, em = fit(Am, yy, gg), fit(np.hstack([Am, Vm]), yy, gg)
    Ac, Vc = A["clean"][tr], Xv[tr]
    ed = fit(np.vstack([np.hstack([Ac, Vc]), np.hstack([np.tile(Ac.mean(0), (len(tr), 1)), Vc]), np.hstack([Ac, np.tile(Vc.mean(0), (len(tr), 1))])]), np.tile(ytr, 3), np.tile(gtr, 3))
    # inner out-of-fold probabilities of the training clips and their noisy copies, for the gates
    pv, pac, pam = (np.zeros((len(yy), 8)) for _ in range(3))
    n = len(tr)
    for a, b in ev.actor_folds(gtr, cfg["inner_folds"], 0):
        ba, bb = np.concatenate([a + n * c for c in range(4)]), np.concatenate([b + n * c for c in range(4)])
        pv[bb] = np.tile(clone(vis.best_estimator_).fit(Vc[a], ytr[a]).predict_proba(Vc[b]), (4, 1))
        pac[bb] = clone(ac.best_estimator_).fit(Ac[a], ytr[a]).predict_proba(Am[bb])
        pam[bb] = clone(am.best_estimator_).fit(Am[ba], yy[ba]).predict_proba(Am[bb])
    qq = np.concatenate([Q[c][tr] for c in copies])
    tc, tm = fit_gate(pac, pv, yy, qq), fit_gate(pam, pv, yy, qq)
    wa = np.exp(-ev.inner_log_loss(ac, Ac, ytr, gtr, cfg))
    wv = np.exp(-ev.inner_log_loss(vis, Vc, ytr, gtr, cfg)) * conf[te]
    out, weights = {}, {}
    V = vis.predict_proba(Xv[te])
    for c in conds:
        X = A[c][te]
        C, M = ac.predict_proba(X), am.predict_proba(X)
        both, gc, gm = np.hstack([X, Xv[te]]), gate(tc, Q[c][te])[:, None], gate(tm, Q[c][te])[:, None]
        out[c] = {"visual": V, "audio_clean": C, "early_clean": ec.predict_proba(both), "mean_clean": (C + V) / 2, "reliability_clean": (wa * C + wv[:, None] * V) / (wa + wv)[:, None],
                  "gate_clean": gc * C + (1 - gc) * V, "audio_mixed": M, "early_mixed": em.predict_proba(both), "mean_mixed": (M + V) / 2, "gate_mixed": gm * M + (1 - gm) * V, "early_dropout": ed.predict_proba(both)}
        weights[c] = (float(gc.mean()), float(gm.mean()))
    return k, te, out, weights, {"fold": k, "gate_clean": list(map(float, tc)), "gate_mixed": list(map(float, tm)),
                                 "C": {m: float(e.best_params_["logisticregression__C"]) for m, e in (("visual", vis), ("audio_clean", ac), ("early_clean", ec), ("audio_mixed", am), ("early_mixed", em), ("early_dropout", ed))}}


def cmd_run(a):
    from sklearn.metrics import confusion_matrix

    from presenq_cpu.utils.files import write_csv
    cfg, pcfg, out = json.loads(CONFIG.read_text()), pl.config(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = pl.load_rows(a.cache, pcfg)
    audio = pickle.loads((Path(a.work) / "audio_versions.pkl").read_bytes())
    y, g = np.array([r["emotion"] for r in rows]), np.array([r["actor"] for r in rows])
    assert not pl.held_out(pcfg) & set(g.tolist())
    names, conds = ev.matrix(rows, "audio")[1], conditions(cfg)
    versions = conds + ["train0", "train1", "train2"]
    d = {"y": y, "g": g, "Xv": ev.matrix(rows, "face")[0], "conf": np.array([r["face"]["conf"] for r in rows]), "conds": conds,
         "A": {v: np.array([[audio[r["clip"]][v][n] for n in names] for r in rows]) for v in versions}, "Q": {v: np.array([audio[r["clip"]][v]["quality"] for r in rows]) for v in versions}}
    P = {c: {s: np.zeros((len(y), 8)) for s in SYSTEMS} for c in conds}
    chosen, W = [], []
    with ProcessPoolExecutor(4) as ex:
        for k, te, o, w, ch in ex.map(fold_job, [(k, tr, te, d, pcfg) for k, (tr, te) in enumerate(ev.actor_folds(g, pcfg["outer_folds"], pcfg["seed"]))]):
            for c in conds:
                for s in SYSTEMS:
                    P[c][s][te] = o[c][s]
            chosen.append(ch)
            W.append(w)
    actors = np.unique(g)
    pred = {c: {s: ev.LABELS[p.argmax(1)] for s, p in P[c].items()} for c in conds}
    cms = {(c, s): np.stack([confusion_matrix(y[g == x], pred[c][s][g == x], labels=ev.LABELS) for x in actors]) for c in conds for s in SYSTEMS}
    idx = np.random.default_rng(pcfg["seed"]).integers(0, len(actors), (pcfg["bootstrap"], len(actors)))
    U = unseen(cfg)
    pooled = {k: ev._f1_from_cm(v.sum(0)) for k, v in cms.items()}
    boot = {k: ev._f1_from_cm(v[idx].sum(1)) for k, v in cms.items()}
    write_csv(out / "macro_f1_by_condition.csv", [{"condition": c, **{s: float(pooled[c, s]) for s in SYSTEMS}} for c in conds])
    summary = []
    for s in SYSTEMS:
        b = np.mean([boot[c, s] for c in U], 0)
        summary.append({"system": s, "clean": float(pooled["clean", s]), "unseen_noise_mean": float(np.mean([pooled[c, s] for c in U])), "ci_low": float(np.percentile(b, 2.5)), "ci_high": float(np.percentile(b, 97.5)),
                        "worst_unseen": float(min(pooled[c, s] for c in U)), "reverb": float(pooled["reverb", s])})
    write_csv(out / "summary.csv", summary)
    per = {s: np.mean([ev._f1_from_cm(cms[c, s]) for c in U], 0) for s in SYSTEMS}
    write_csv(out / "per_actor_unseen_noise.csv", [{"actor": int(x), **{s: float(per[s][i]) for s in SYSTEMS}} for i, x in enumerate(actors)])
    write_csv(out / "planned_comparisons.csv", ev.compare(per, PLANNED))
    clean = {s: ev._f1_from_cm(cms["clean", s]) for s in SYSTEMS}
    write_csv(out / "exploratory_clean_comparisons.csv", ev.compare(clean, [("gate_mixed", "early_clean"), ("early_mixed", "early_clean"), ("gate_mixed", "visual")]))
    write_csv(out / "gate_weight_on_audio.csv", [{"condition": c, "median_quality_db": float(np.median(d["Q"][c])), "gate_clean": float(np.mean([w[c][0] for w in W])), "gate_mixed": float(np.mean([w[c][1] for w in W]))} for c in conds])
    write_csv(out / "predictions.csv", [{"condition": c, "clip": r["clip"], "actor": r["actor"], "true": r["emotion"], **{s: int(pred[c][s][i]) for s in SYSTEMS}} for c in conds for i, r in enumerate(rows)])
    from importlib.metadata import version
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "manifest.json").write_text(json.dumps({"protocol": cfg["protocol"], "git_commit": git, "platform": "development container (not Kaggle)", "created_utc": time.strftime("%FT%TZ", time.gmtime()), "config": cfg, "chosen": chosen,
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "librosa")}, "sha256": {p.name: pl.digest(p, "sha256") for p in sorted(out.glob("*.csv"))}}, indent=2) + "\n")
    for f in ("summary", "planned_comparisons", "macro_f1_by_condition", "gate_weight_on_audio", "exploratory_clean_comparisons"):
        print((out / f"{f}.csv").read_text())


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.noise_aware")
    ap.add_argument("cmd", choices=("features", "run"))
    for x in ("sound", "demand", "cache", "work", "out"):
        ap.add_argument("--" + x)
    a = ap.parse_args()
    {"features": cmd_features, "run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    main()
