"""The sealed-actor test of docs/protocol/SEALED_TEST_PLAN.md.

python -m presenq_cpu.experiments.sealed rehearse --cache DIR --work DIR --sound DIR --demand DIR --out DIR   development actors only
python -m presenq_cpu.experiments.sealed fit      --cache DIR --work DIR --out results/historical_holdout                 trains the seven systems on 18 actors
python -m presenq_cpu.experiments.sealed score    --archives DIR --demand DIR --landmarker M.task --out results/historical_holdout --go docs/protocol/SEALED_GO.json
`score` ran once, on 2026-12-28, and is closed in this repository. Its code stays here so that the test can be read.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.experiments import features as ft
from presenq_cpu.experiments import noise_aware as na
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.utils.paths import ROOT

CONFIG = ROOT / "configs/experiments/sealed.json"
SYSTEMS = ("audio", "visual", "early_clean", "early_noisy", "late_mean", "late_reliability", "early_dropout")
TESTS = (("noise", "early_noisy", "early_clean"), ("clean", "early_clean", "audio"))
ESTIMATES = (("noise", "early_noisy", "visual"), ("clean", "early_clean", "visual"))


def noise_conditions(cfg):
    return [f"{n}_{s}" for n in cfg["noise_places"] for s in cfg["snr_db"]]


def all_noise(folder, places) -> dict:
    out = {}
    for f in ("noise_aware", "noise_combined"):
        c = json.loads((ROOT / f"configs/experiments/{f}.json").read_text())
        c["demand"]["md5"] = {k: v for k, v in c["demand"]["md5"].items() if k in places}
        out |= na.load_noise(folder, c)
    return out


def noisy_features(clip, y, cfg) -> dict:
    out = {"clean": ft.audio_features(y)}
    for n in cfg["noise_places"]:
        for s in cfg["snr_db"]:
            out[f"{n}_{s}"] = ft.audio_features(na.mix(y, na.NOISE[n], s, na.rng_for(clip, f"sealed{n}{s}", cfg["noise_seed"])))
    return out


def _start(folder, places):
    na.NOISE.update(all_noise(folder, places))


# ---------- training ----------
def train(rows, versions, pcfg) -> dict:
    """The seven systems on the given development clips. `versions` holds the noisy training copies of amendment 7."""
    from presenq_cpu.fusion.dropout import dropout_rows
    y, g = np.array([r["emotion"] for r in rows]), np.array([r["actor"] for r in rows])
    _, an = ev.matrix(rows, "audio")
    V, vn = ev.matrix(rows, "face")
    A = {c: np.array([[versions[r["clip"]][c][n] for n in an] for r in rows]) for c in ("clean", "train0", "train1", "train2")}
    fit = lambda X, k=1: ev.fit("lr", X, np.tile(y, k), np.tile(g, k), pcfg)
    m = {"audio": fit(A["clean"]), "visual": fit(V), "early_clean": fit(np.hstack([A["clean"], V])),
         "early_noisy": fit(np.hstack([np.vstack([A[c] for c in ("clean", "train0", "train1", "train2")]), np.tile(V, (4, 1))]), 4), "early_dropout": fit(dropout_rows(A["clean"], V), 3)}
    return {"models": {k: e.best_estimator_ for k, e in m.items()}, "C": {k: float(e.best_params_["logisticregression__C"]) for k, e in m.items()}, "audio_names": an, "visual_names": vn, "visual_mean": V.mean(0),
            "w_audio": float(np.exp(-ev.inner_log_loss(m["audio"], A["clean"], y, g, pcfg))), "w_visual": float(np.exp(-ev.inner_log_loss(m["visual"], V, y, g, pcfg))), "actors": sorted(set(g.tolist()))}


def predict(b, audio, face) -> dict:
    """Class probabilities of the seven systems. A clip without face features gets the training mean and no weight on its face."""
    A = np.array([[a[n] for n in b["audio_names"]] for a in audio])
    V = np.array([b["visual_mean"] if f is None else [f[n] for n in b["visual_names"]] for f in face])
    q = np.array([0.0 if f is None else f["conf"] for f in face])[:, None]
    p, both = {k: b["models"][k].predict_proba(x) for k, x in (("audio", A), ("visual", V))}, np.hstack([A, V])
    p |= {k: b["models"][k].predict_proba(both) for k in ("early_clean", "early_noisy", "early_dropout")}
    wa, wv = b["w_audio"], q * b["w_visual"]
    p["late_mean"], p["late_reliability"] = (p["audio"] + p["visual"]) / 2, (wa * p["audio"] + wv * p["visual"]) / (wa + wv)
    return p


# ---------- evaluation ----------
def sign_flip(d) -> tuple:
    """Exact p values for a positive mean: one-sided, two-sided."""
    d = np.asarray(d, float)
    s = np.array(list(itertools.product((1, -1), repeat=len(d)))) @ d
    return float(np.mean(s >= d.sum() - 1e-12)), float(np.mean(np.abs(s) >= abs(d.sum()) - 1e-12))


def verdict(diff, p, allowed, alpha) -> str:
    if diff <= 0:
        return "not reproduced on six unseen actors"
    if p <= alpha and allowed:
        return "confirmed on six unseen actors"
    return "same direction on six unseen actors, not confirmed"


def evaluate(rows, audio, b, cfg, out, note):
    """rows: clip, actor, emotion, face features or None. audio: clip -> condition -> features."""
    from scipy.stats import t as student
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef

    from presenq_cpu.utils.files import write_csv
    y, g = np.array([r["emotion"] for r in rows]), np.array([r["actor"] for r in rows])
    actors, conds = np.unique(g), ["clean", *noise_conditions(cfg)]
    f1 = lambda t, p: float(f1_score(t, p, average="macro", labels=ev.LABELS, zero_division=0))
    table, per, raw = [], {}, []
    for c in conds:
        prob = predict(b, [audio[r["clip"]][c] for r in rows], [r["face"] for r in rows])
        pred = {s: ev.LABELS[prob[s].argmax(1)] for s in SYSTEMS}
        for s in SYSTEMS:
            per[c, s] = np.array([f1(y[g == a], pred[s][g == a]) for a in actors])
            table.append({"condition": c, "system": s, "macro_f1": f1(y, pred[s]), "accuracy": float(accuracy_score(y, pred[s])), "mcc": float(matthews_corrcoef(y, pred[s]))})
        raw += [{"condition": c, "clip": r["clip"], "actor": r["actor"], "true": r["emotion"], **{s: int(pred[s][i]) for s in SYSTEMS}} for i, r in enumerate(rows)]
        if c == "clean":
            for s in ("early_clean", "early_noisy"):
                write_csv(out / f"confusion_{s}.csv", [{"true": int(t), **{f"pred_{int(k)}": int(v) for k, v in zip(ev.LABELS, row)}} for t, row in zip(ev.LABELS, confusion_matrix(y, pred[s], labels=ev.LABELS))])
    means = {**{("clean", s): per["clean", s] for s in SYSTEMS}, **{("noise", s): np.mean([per[c, s] for c in noise_conditions(cfg)], 0) for s in SYSTEMS}}
    res, allowed = [], True
    for i, (k, x, z) in enumerate(TESTS + ESTIMATES):
        d = means[k, x] - means[k, z]
        half = float(student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d)))
        row = {"kind": "test" if i < len(TESTS) else "estimate", "clips": k, "a": x, "b": z, "mean_difference": float(d.mean()), "t_low": float(d.mean() - half), "t_high": float(d.mean() + half), "actors_better": int((d > 0).sum()), "actors": len(d)}
        if i < len(TESTS):
            one, two = sign_flip(d)
            row |= {"p_one_sided": one, "p_two_sided": two, "verdict": verdict(d.mean(), one, allowed, cfg["alpha_one_sided"])}
            allowed = allowed and row["verdict"].startswith("confirmed")
        else:
            row |= {"p_one_sided": "", "p_two_sided": "", "verdict": ("higher" if d.mean() > 0 else "lower") + " on six unseen actors, estimate only"}
        res.append(row)
    write_csv(out / "scores.csv", table)
    write_csv(out / "per_actor.csv", [{"actor": int(a), **{f"{k}: {s}": float(v[i]) for (k, s), v in means.items()}} for i, a in enumerate(actors)])
    write_csv(out / "predictions.csv", raw)
    write_csv(out / "comparisons.csv", res)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / "manifest.json").write_text(json.dumps({"protocol": cfg["protocol"], "note": note, "git_commit": git, "created_utc": time.strftime("%FT%TZ", time.gmtime()), "clips": len(rows), "test_actors": [int(a) for a in actors], "training_actors": b["actors"], "C": b["C"],
        "clips_without_face": [r["clip"] for r in rows if r["face"] is None], "sha256": {p.name: pl.digest(p, "sha256") for p in sorted(out.glob("*.csv"))}}, indent=2) + "\n")
    print((out / "comparisons.csv").read_text())


# ---------- commands ----------
def cmd_rehearse(a):
    cfg, pcfg = json.loads(CONFIG.read_text()), pl.config()
    rows, versions = pl.load_rows(a.cache, pcfg), pickle.loads((Path(a.work) / "audio_versions.pkl").read_bytes())
    dev, rng = sorted({r["actor"] for r in rows}), np.random.default_rng(cfg["rehearsal_seed"])
    test = {int(x) for sex in (1, 0) for x in rng.choice([d for d in dev if d % 2 == sex], 3, False)}
    assert not test & pl.held_out(pcfg)
    b = train([r for r in rows if r["actor"] not in test], versions, pcfg)
    jobs = [(c, z[c], cfg) for x in sorted(test) for z in [np.load(Path(a.sound) / f"{x:02d}.npz")] for c in z.files]
    with ProcessPoolExecutor(4, initializer=_start, initargs=(a.demand, cfg["noise_places"])) as ex:
        audio = dict(zip([j[0] for j in jobs], ex.map(noisy_features, *zip(*jobs), chunksize=12)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    evaluate([r for r in rows if r["actor"] in test], audio, b, cfg, out, "REHEARSAL on development actors. A software check, no evidence.")


def cmd_fit(a):
    pcfg, out = pl.config(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "models.pkl").exists():
        raise SystemExit("refused: the models are already fixed")
    b = train(pl.load_rows(a.cache, pcfg), pickle.loads((Path(a.work) / "audio_versions.pkl").read_bytes()), pcfg)
    assert len(b["actors"]) == 18 and not pl.held_out(pcfg) & set(b["actors"])
    (out / "models.pkl").write_bytes(pickle.dumps(b))
    from importlib.metadata import version
    (out / "models.json").write_text(json.dumps({"sha256": pl.digest(out / "models.pkl", "sha256"), "C": b["C"], "w_audio": b["w_audio"], "w_visual": b["w_visual"], "training_actors": b["actors"],
        "packages": {p: version(p) for p in ("numpy", "scikit-learn", "librosa", "mediapipe", "opencv-python-headless", "av")}}, indent=2) + "\n")
    print((out / "models.json").read_text())


def check_go(go, out, models_sha) -> dict:
    """The one gate in front of the sealed recordings."""
    if (Path(out) / "predictions.csv").exists() or (Path(out) / "comparisons.csv").exists():
        raise SystemExit("refused: the sealed test has already been run")
    if not Path(go).exists():
        raise SystemExit("refused: no second go-ahead from the researcher")
    d = json.loads(Path(go).read_text())
    if d.get("approved") is not True or not d.get("approved_by") or not d.get("date"):
        raise SystemExit("refused: the go-ahead is incomplete")
    if d.get("plan_sha256") != pl.digest(ROOT / "docs/protocol/SEALED_TEST_PLAN.md", "sha256") or d.get("models_sha256") != models_sha:
        raise SystemExit("refused: the plan or the models differ from what was approved")
    return d


def extract(archive, landmarker, cfg, pcfg, allowed: dict, limit=None) -> list:
    """Rows with face features and the sound of every clip in one actor's archive."""
    out = []
    with zipfile.ZipFile(archive) as z, tempfile.TemporaryDirectory() as tmp:
        members = sorted(m for m in z.namelist() if m.endswith(".mp4") and Path(m).name.startswith("01-01"))
        actors = {ft.parse_name(m)["actor"] for m in members}
        if len(actors) != 1 or str(next(iter(actors))) not in allowed:
            raise SystemExit("refused: unexpected actor in the archive")
        if pl.digest(archive, "md5") != allowed[str(actors.pop())]:
            raise SystemExit("MD5 differs from the published Zenodo value")
        for m in members[:limit]:
            meta, path = ft.parse_name(m), z.extract(m, tmp)
            try:
                face = pl.face_functionals(*pl.track_face(path, landmarker, 1, pcfg["input_width"]))
            except ValueError:
                face = None                                               # counted, and set to the training mean
            out.append({"clip": meta["clip"], "actor": meta["actor"], "emotion": meta["emotion"], "face": face, "sound": pl.decode_audio(path, pcfg["sample_rate"])})
            os.unlink(path)
    return out


def cmd_score(a):
    cfg, pcfg, out = json.loads(CONFIG.read_text()), pl.config(), Path(a.out)
    go = check_go(a.go, out, pl.digest(out / "models.pkl", "sha256"))     # before any archive is touched
    assert {int(k) for k in cfg["md5"]} == pl.held_out(pcfg)
    if pl.digest(a.landmarker, "sha256") != pcfg["landmarker_sha256"]:
        raise SystemExit("the landmark model differs from the one in the configuration")
    b = pickle.loads((out / "models.pkl").read_bytes())
    archives = [Path(a.archives) / f"Video_Speech_Actor_{int(k):02d}.zip" for k in cfg["md5"]]
    with ProcessPoolExecutor(3) as ex:
        rows = [r for part in ex.map(extract, archives, *[itertools.repeat(v) for v in (a.landmarker, cfg, pcfg, cfg["md5"])]) for r in part]
    assert len(rows) == 360 and {r["actor"] for r in rows} == pl.held_out(pcfg)
    with ProcessPoolExecutor(4, initializer=_start, initargs=(a.demand, cfg["noise_places"])) as ex:
        audio = dict(zip([r["clip"] for r in rows], ex.map(noisy_features, *zip(*[(r["clip"], r["sound"], cfg) for r in rows]), chunksize=12)))
    evaluate(rows, audio, b, cfg, out, f"Sealed test, go-ahead by {go['approved_by']} on {go['date']}")


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.sealed")
    ap.add_argument("cmd", choices=("rehearse", "fit", "score"))
    for x in ("cache", "work", "sound", "demand", "archives", "landmarker", "out", "go"):
        ap.add_argument("--" + x)
    a = ap.parse_args()
    if a.cmd == "score":
        raise SystemExit("closed: the six held-out actors were scored once on 2026-12-28 and must not be scored again (docs/protocol/SEALED_TEST_PLAN.md)")
    {"rehearse": cmd_rehearse, "fit": cmd_fit, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
