"""Protocol amendment 10: published wav2vec 2.0 speech features against our audio features. Development actors only.

python -m presenq_cpu.experiments.w2v2 features --model M.onnx --sound DIR --demand DIR --work DIR
python -m presenq_cpu.experiments.w2v2 run      --cache PIPELINE_CACHE --work DIR --out results/development/w2v2 [--grid wide]
python -m presenq_cpu.experiments.w2v2 cost     --model M.onnx --cache PIPELINE_CACHE --out results/development/w2v2
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.audio.wav2vec import embed, session
from presenq_cpu.experiments import noise_aware as na
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.utils.paths import ROOT

CONFIG = ROOT / "configs/models/w2v2.json"
FRONT = ("ours", "w2v2")
KINDS = ("audio", "early", "mean", "reliability")
SYSTEMS = ("visual", *(f"{f}_{k}_{t}" for f in FRONT for k in KINDS for t in ("clean", "noisy")))
PLANNED = [("clean", "w2v2_early_clean", "ours_early_clean"), ("noise", "w2v2_early_noisy", "ours_early_noisy"), ("clean", "w2v2_early_clean", "visual"), ("noise", "w2v2_early_noisy", "visual")]
EXPLORATORY = [("noise", "ours_early_noisy", "ours_reliability_noisy"), ("noise", "ours_early_noisy", "ours_mean_noisy"), ("noise", "ours_early_noisy", "visual"), ("clean", "w2v2_audio_clean", "ours_audio_clean"),
               ("noise", "w2v2_early_noisy", "w2v2_early_clean"), ("noise", "w2v2_audio_noisy", "ours_audio_noisy")]
SESSION = None


def configs():
    return json.loads(na.CONFIG.read_text()), json.loads((ROOT / "configs/experiments/noise_combined.json").read_text())


def signals(clip, y, old, new) -> dict:
    """The very signals of amendments 7 and 8."""
    out = {"clean": y}
    order = na.rng_for(clip, "levels", old["seed"]).permutation(old["train_snr_db"])
    for i, (n, s) in enumerate(zip(old["train_noise"], order)):
        out[f"train{i}"] = na.mix(y, na.NOISE.get(n), float(s), na.rng_for(clip, "train" + n, old["seed"]))
    for cfg in (old, new):
        for n in cfg["test_noise"]:
            for s in cfg["test_snr_db"]:
                out[f"{n}_{s}"] = na.mix(y, na.NOISE[n], s, na.rng_for(clip, f"test{n}{s}", cfg["seed"]))
    return out


def _init(model, folder):
    global SESSION
    SESSION = session(model)
    for c in configs():
        na.NOISE.update(na.load_noise(folder, c))


def _clip(job):
    clip, y = job
    return clip, {k: embed(SESSION, v) for k, v in signals(clip, y, *configs()).items()}


def cmd_features(a):
    if pl.digest(a.model, "sha256") != json.loads(CONFIG.read_text())["model"]["onnx_sha256"]:
        raise SystemExit("the model differs from the one in the configuration")
    part = Path(a.work) / "w2v2_parts"
    part.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(4, initializer=_init, initargs=(a.model, a.demand)) as ex:
        for p in sorted(Path(a.sound).glob("*.npz")):                    # one actor at a time, so a stopped run resumes
            f = part / f"{p.stem}.pkl"
            if int(p.stem) in pl.held_out(pl.config()):
                raise SystemExit("refused: test actor")
            if not f.exists():
                z = np.load(p)
                f.with_suffix(".tmp").write_bytes(pickle.dumps(dict(ex.map(_clip, [(c, z[c]) for c in z.files]))))
                f.with_suffix(".tmp").rename(f)
                print("actor", p.stem, time.strftime("%T"), flush=True)


def fold_job(job):
    k, tr, te, d, cfg = job
    y, g, Xv = d["y"], d["g"], d["Xv"]
    copies = ("clean", "train0", "train1", "train2")
    fit = lambda X, r: ev.fit("lr", X, np.tile(y[tr], r), np.tile(g[tr], r), cfg)
    loss = lambda m, X, r: np.exp(-ev.inner_log_loss(m, X, np.tile(y[tr], r), np.tile(g[tr], r), cfg))
    vis = fit(Xv[tr], 1)
    pv, wv = vis.predict_proba(Xv[te]), (loss(vis, Xv[tr], 1) * d["conf"][te])[:, None]
    out, C = {c: {"visual": pv} for c in d["conds"]}, {"visual": vis.best_params_["logisticregression__C"]}
    for f in FRONT:
        A = d["A"][f]
        for t, r in (("clean", 1), ("noisy", 4)):
            X = np.vstack([A[c][tr] for c in copies[:r]])
            au, ea = fit(X, r), fit(np.hstack([X, np.tile(Xv[tr], (r, 1))]), r)
            wa = loss(au, X, r)
            C |= {f"{f}_audio_{t}": au.best_params_["logisticregression__C"], f"{f}_early_{t}": ea.best_params_["logisticregression__C"]}
            for c in d["conds"]:
                pa = au.predict_proba(A[c][te])
                out[c] |= {f"{f}_audio_{t}": pa, f"{f}_early_{t}": ea.predict_proba(np.hstack([A[c][te], Xv[te]])), f"{f}_mean_{t}": (pa + pv) / 2, f"{f}_reliability_{t}": (wa * pa + wv * pv) / (wa + wv)}
    return te, out, {"fold": k, "C": {s: float(v) for s, v in C.items()}}


def cmd_run(a):
    from sklearn.metrics import accuracy_score, confusion_matrix

    from presenq_cpu.utils.files import write_csv
    cfg, pcfg, out, work = json.loads(CONFIG.read_text()), pl.config(), Path(a.out) / a.grid, Path(a.work)
    if a.grid == "wide":
        pcfg["C_grid_lr"] = cfg["C_grid_wide"]
    out.mkdir(parents=True, exist_ok=True)
    rows = pl.load_rows(a.cache, pcfg)
    y, g = np.array([r["emotion"] for r in rows]), np.array([r["actor"] for r in rows])
    assert not pl.held_out(pcfg) & set(g.tolist())
    ours, new = (pickle.loads((work / f).read_bytes()) for f in ("audio_versions.pkl", "audio_new_noise.pkl"))
    w2v = {k: v for p in sorted((work / "w2v2_parts").glob("*.pkl")) for k, v in pickle.loads(p.read_bytes()).items()}
    names, (o, n) = ev.matrix(rows, "audio")[1], configs()
    noise = na.unseen(o) + na.unseen(n)
    conds, every = ["clean", *noise], ["clean", "train0", "train1", "train2", *noise]
    d = {"y": y, "g": g, "Xv": ev.matrix(rows, "face")[0], "conf": np.array([r["face"]["conf"] for r in rows]), "conds": conds,
         "A": {"ours": {v: np.array([[(new if v in na.unseen(n) else ours)[r["clip"]][v][x] for x in names] for r in rows]) for v in every}, "w2v2": {v: np.array([w2v[r["clip"]][v] for r in rows]).astype(float) for v in every}}}
    pred, chosen = {c: {s: np.zeros(len(y), int) for s in SYSTEMS} for c in conds}, []
    with ProcessPoolExecutor(4) as ex:
        for te, r, ch in ex.map(fold_job, [(k, tr, te, d, pcfg) for k, (tr, te) in enumerate(ev.actor_folds(g, pcfg["outer_folds"], pcfg["seed"]))]):
            for c in conds:
                for s in SYSTEMS:
                    pred[c][s][te] = ev.LABELS[r[c][s].argmax(1)]
            chosen.append(ch)
    actors = np.unique(g)
    cms = {(c, s): np.stack([confusion_matrix(y[g == x], pred[c][s][g == x], labels=ev.LABELS) for x in actors]) for c in conds for s in SYSTEMS}
    pooled = {k: float(ev._f1_from_cm(v.sum(0))) for k, v in cms.items()}
    idx = np.random.default_rng(pcfg["seed"]).integers(0, len(actors), (pcfg["bootstrap"], len(actors)))
    sets = {"clean": ["clean"], "noise": noise, "set1": na.unseen(o), "set2": na.unseen(n), **{f"noise_{s}db": [c for c in noise if c.endswith(f"_{s}")] for s in o["test_snr_db"]}}
    summary = []
    for s in SYSTEMS:
        row = {"system": s, "clean_accuracy": float(accuracy_score(y, pred["clean"][s]))} | {k: float(np.mean([pooled[c, s] for c in v])) for k, v in sets.items()}
        for k in ("clean", "noise"):
            b = np.mean([ev._f1_from_cm(cms[c, s][idx].sum(1)) for c in sets[k]], 0)
            row |= {k + "_low": float(np.percentile(b, 2.5)), k + "_high": float(np.percentile(b, 97.5))}
        summary.append(row | {"worst": min(pooled[c, s] for c in noise)})
    write_csv(out / "summary.csv", summary)
    write_csv(out / "macro_f1_by_condition.csv", [{"condition": c, **{s: pooled[c, s] for s in SYSTEMS}} for c in conds])
    per = {f"{k}: {s}": np.mean([ev._f1_from_cm(cms[c, s]) for c in sets[k]], 0) for k in ("clean", "noise") for s in SYSTEMS}
    for f, plan in (("planned_comparisons", PLANNED), ("exploratory_comparisons", EXPLORATORY)):
        write_csv(out / f"{f}.csv", ev.compare(per, [(f"{k}: {x}", f"{k}: {z}") for k, x, z in plan]))
    write_csv(out / "per_actor.csv", [{"actor": int(x), **{k: float(v[i]) for k, v in per.items()}} for i, x in enumerate(actors)])
    if a.grid == "main":
        write_csv(out / "predictions.csv", [{"condition": c, "clip": r["clip"], "actor": r["actor"], "true": r["emotion"], **{s: int(pred[c][s][i]) for s in SYSTEMS}} for c in conds for i, r in enumerate(rows)])
    from importlib.metadata import version
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / "manifest.json").write_text(json.dumps({"protocol": cfg["protocol"], "grid": pcfg["C_grid_lr"], "git_commit": git, "platform": "development container (not Kaggle)", "created_utc": time.strftime("%FT%TZ", time.gmtime()), "chosen": chosen,
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "librosa", "onnxruntime")}, "sha256": {p.name: pl.digest(p, "sha256") for p in sorted(out.glob("*.csv"))}}, indent=2) + "\n")
    for f in ("summary", "planned_comparisons", "exploratory_comparisons"):
        print((out / f"{f}.csv").read_text())


def cmd_worker(a):
    import resource
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: a.cores])
    clips = sorted((Path(a.cache) / "bench").glob("*.mp4"))
    if a.front == "w2v2":
        s = session(a.model, a.cores)
        run = lambda y: embed(s, y)
    else:
        from presenq_cpu.audio.handcrafted import audio_features as run
    ms, sec = [], []
    for i, c in enumerate(clips[:2] + clips):                            # two warm-up clips, as in the main benchmark
        y = pl.decode_audio(str(c), 16000)
        t = time.perf_counter()
        run(y)
        if i >= 2:
            ms.append(1000 * (time.perf_counter() - t))
            sec.append(len(y) / 16000)
    print(json.dumps({"front_end": a.front, "cores": a.cores, "clips": len(ms), "p50_ms": float(np.median(ms)), "p95_ms": float(np.percentile(ms, 95)), "real_time_factor": sum(ms) / 1000 / sum(sec), "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}))


def cmd_cost(a):
    from presenq_cpu.utils.files import write_csv
    res = []
    for f in FRONT:
        for n in (1, 4):
            env = {**os.environ, **{k: str(n) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
            res.append(json.loads(subprocess.run([sys.executable, "-W", "ignore", "-m", "presenq_cpu.experiments.w2v2", "worker", "--front", f, "--cores", str(n), "--model", a.model, "--cache", a.cache], env=env, capture_output=True, text=True, check=True).stdout.splitlines()[-1]))
            print(res[-1])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    write_csv(Path(a.out) / "audio_stage_cost.csv", res)


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.experiments.w2v2")
    ap.add_argument("cmd", choices=("features", "run", "cost", "worker"))
    for x in ("model", "sound", "demand", "work", "cache", "out", "front"):
        ap.add_argument("--" + x)
    ap.add_argument("--grid", choices=("main", "wide"), default="main")
    ap.add_argument("--cores", type=int, default=1)
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
