"""Part H of docs/protocol/specs_protocol.md: twelve new cafes, frame sampling and degraded video with voices in training. Development actors only, CPU only.

python -m presenq_cpu.experiments.cafes fetch    --noise DIR
python -m presenq_cpu.experiments.cafes features --model M.onnx --sound DIR --noise DIR --work DIR
python -m presenq_cpu.experiments.cafes run      --cache PIPELINE_CACHE --noise DIR --work DIR --out results/acoustic_environments/specs_cafes
"""
from __future__ import annotations

import argparse
import io
import itertools
import json
import pickle
import re
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.experiments import babble as bb
from presenq_cpu.experiments import features as ft
from presenq_cpu.experiments import noise_aware as na
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.experiments import specs as sp
from presenq_cpu.experiments import w2v2 as wv

SEED = 20261231
SETS = {"development": (45739, "TUT-acoustic-scenes-2016-development", 8)}
CAFES = ("a052", "a053", "a060", "a082", "a083", "a106", "a107", "a109", "a126", "a130", "b050", "b056")
VOICES, FIRST, STEADY, HAND = "w2v2_early_babble", "w2v2_early_noisy", "w2v2_early_steady", "ours_early_noisy"
PLANNED = [(VOICES, FIRST), (VOICES, STEADY), (VOICES, "visual"), (VOICES, HAND)]
NOISE: dict = {}


def cmd_fetch(a):
    """Cafe recordings by byte range from the official archives. The zip directory gives the checksum of every file."""
    from presenq_cpu.utils.remote import Remote

    class Buffered(Remote):
        def readinto(self, b):
            data = self.read(min(len(b), self.size - self.pos))
            b[:len(data)] = data
            return len(data)
    out = Path(a.noise)
    out.mkdir(parents=True, exist_ok=True)

    def one(job):
        rec, name, k = job
        with zipfile.ZipFile(io.BufferedReader(Buffered(f"https://zenodo.org/api/records/{rec}/files/{name}.audio.{k}.zip/content"), 9_000_000)) as z:
            for i in z.infolist():
                n = Path(i.filename).name
                if n.endswith(".wav") and n[:4] in CAFES and not (out / n).exists():
                    (out / (n + ".part")).write_bytes(z.read(i))                      # read() compares the CRC
                    (out / (n + ".part")).rename(out / n)
        print(name, k, time.strftime("%T"), flush=True)
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(one, [(r, n, k) for r, n, m in SETS.values() for k in range(1, m + 1)]))


def load_cafes(folder) -> dict:
    """One mono signal at 16 kHz per cafe, its segments in order of time."""
    import soundfile as sf
    from scipy.signal import resample_poly
    out = {}
    for c in CAFES:
        files = sorted(Path(folder).glob(f"{c}_*.wav"), key=lambda p: int(re.match(r"\w+_(\d+)_\d+$", p.stem)[1]))
        assert files, c
        parts = []
        for p in files:
            y, sr = sf.read(p, dtype="float64")
            assert sr == 44100
            parts.append(resample_poly(y.mean(1) if y.ndim == 2 else y, 160, 441))
        out[c] = np.concatenate(parts).astype(np.float32)
    return out


def _init(model, folder):
    wv.SESSION = wv.session(model)
    NOISE.update(load_cafes(folder))


def _clip(job):
    clip, y = job
    v = {c: na.mix(y, n, 0, na.rng_for(clip, "cafe" + c, SEED)) for c, n in NOISE.items()}
    return clip, {"ours": {k: ft.audio_features(x) for k, x in v.items()}, "w2v2": {k: wv.embed(wv.SESSION, x) for k, x in v.items()}}


def cmd_features(a):
    if pl.digest(a.model, "sha256") != json.loads(wv.CONFIG.read_text())["model"]["onnx_sha256"]:
        raise SystemExit("the model differs from the one in the configuration")
    part = Path(a.work) / "cafe_audio"
    part.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4, initializer=_init, initargs=(a.model, a.noise)) as ex:
        for p in sorted(Path(a.sound).glob("*.npz")):
            if int(p.stem) in pl.held_out(pl.config()):
                raise SystemExit("refused: test actor")
            f = part / f"{p.stem}.pkl"
            if not f.exists():
                z = np.load(p)
                f.with_suffix(".tmp").write_bytes(pickle.dumps(dict(ex.map(_clip, [(c, z[c]) for c in z.files]))))
                f.with_suffix(".tmp").rename(f)
                print("actor", p.stem, time.strftime("%T"), flush=True)


def fit_job(job):
    k, tr, name, copies, stride, d, cfg = job
    X, r = np.vstack([d["A"]["w2v2"][c][tr] for c in copies]), len(copies)
    if stride:
        X = np.hstack([X, np.tile(d["V"][stride][tr], (r, 1))])
    return k, name, ev.fit("lr", X, np.tile(d["y"][tr], r), np.tile(d["g"][tr], r), cfg).best_estimator_


def cafe_tests(cafe_f1: dict) -> list:
    """Exact two-sided sign-flip tests with the cafe as the unit, Holm over the family."""
    signs, rows = np.array(list(itertools.product((1, -1), repeat=len(CAFES)))), []
    for a, b in PLANNED:
        x = np.array([cafe_f1[c][a] - cafe_f1[c][b] for c in CAFES])
        rows.append({"a": a, "b": b, "mean_diff": float(x.mean()), "cafes_better": int((x > 0).sum()), "p": float(np.mean(np.abs(signs @ x) >= abs(x.sum()) - 1e-12))})
    top = 0.0
    for rank, r in enumerate(sorted(rows, key=lambda r: r["p"])):
        top = max(top, min(1.0, r["p"] * (len(rows) - rank)))
        r["p_holm"] = top
    return rows


def cmd_run(a):
    from scipy.signal import welch
    from scipy.stats import spearmanr
    from sklearn.metrics import confusion_matrix

    from presenq_cpu.utils.files import write_csv
    d, cfg, out, work = sp.load(a), pl.config(), Path(a.out), Path(a.work)
    out.mkdir(parents=True, exist_ok=True)
    parts = lambda n: {k: v for f in sorted((work / n).glob("*.pkl")) for k, v in pickle.loads(f.read_bytes()).items()}
    new, cafe = parts("babble_audio"), parts("cafe_audio")
    for t in bb.KINDS:
        for c in bb.EXTRA[t]:
            d["A"]["w2v2"][c] = np.array([new[r["clip"]]["w2v2"][c] for r in d["rows"]]).astype(float)
    for c in CAFES:
        d["A"]["w2v2"][c] = np.array([cafe[r["clip"]]["w2v2"][c] for r in d["rows"]]).astype(float)
        d["A"]["ours"][c] = np.array([[cafe[r["clip"]]["ours"][c][n] for n in d["audio_names"]] for r in d["rows"]])
    y, g = d["y"], d["g"]
    folds = list(ev.actor_folds(g, cfg["outer_folds"], cfg["seed"]))
    voices, steady = sp.COPIES + bb.EXTRA["babble"], sp.COPIES + bb.EXTRA["steady"]
    small = {"A": {"w2v2": {c: d["A"]["w2v2"][c] for c in {*voices, *steady}}}, "V": {s: d["V"][s] for s in (1, 2, 4)}, "y": y, "g": g}
    want = [(VOICES, voices, 1), (VOICES + "_stride2", voices, 2), (VOICES + "_stride4", voices, 4), ("w2v2_audio_babble", voices, 0), (STEADY, steady, 1)]
    models = {k: dict(v["models"]) for k, v in pickle.loads((work / "specs_models.pkl").read_bytes()).items()}
    with ProcessPoolExecutor(4) as ex:
        for k, n, m in ex.map(fit_job, [(k, tr, n, c, s, small, cfg) for n, c, s in want for k, (tr, _) in enumerate(folds)]):
            models[k][n] = m
    hard, core = {}, ["clean", *sp.NOISE]

    def score(film, cond, s):
        p = np.zeros(len(y), int)
        for k, (tr, te) in enumerate(folds):
            stride = int(s[-1]) if "stride" in s else 1
            V = d["V"][stride if film == "clean" else film][te].copy()
            V[np.isnan(V).any(1)] = d["V"][1][tr].mean(0)
            A = None if s == "visual" else d["A"][s.split("_")[0]][cond][te]
            X = V if s == "visual" else A if "_audio_" in s else np.hstack([A, V])
            p[te] = ev.LABELS[models[k][s].predict_proba(X).argmax(1)]
        hard[film, cond, s] = p
    for s in (VOICES, VOICES + "_stride2", VOICES + "_stride4"):
        for c in core:
            score("clean", c, s)
    for film in ("blur", "dark"):
        for c in core:
            for s in (VOICES, "w2v2_audio_babble"):
                score(film, c, s)
    for c in CAFES:
        for s in ("visual", HAND, FIRST, STEADY, VOICES, "w2v2_audio_babble", "ours_early_clean", "w2v2_early_clean"):
            score("clean", c, s)
    # models refitted here must give the labels stored by part G
    old = np.load(sp.ROOT / "results/development/specs_babble/predictions.npz")
    for key, p in zip(old["keys"], old["predicted"]):
        c, s = str(key).split("|")
        if s == VOICES and c in core:
            assert (hard["clean", c, s] == p).all(), key
    actors = np.unique(g)
    cms = {k: np.stack([confusion_matrix(y[g == x], v[g == x], labels=ev.LABELS) for x in actors]) for k, v in hard.items()}
    f1 = {k: float(ev._f1_from_cm(v.sum(0))) for k, v in cms.items()}
    rows = []
    for film, s in dict.fromkeys((f, s) for f, c, s in hard if c == "clean"):
        n = [f1[film, c, s] for c in sp.NOISE]
        rows.append({"picture": film, "system": s, "clean": f1[film, "clean", s], "noise_mean": float(np.mean(n)), "worst": min(n), "worst_condition": sp.NOISE[int(np.argmin(n))]})
    write_csv(out / "summary.csv", rows)
    names = [s for f, c, s in hard if c == CAFES[0]]
    noise, table = load_cafes(a.noise), []
    for c in CAFES:
        fr, p = welch(noise[c].astype(float), 16000, nperseg=1024)
        table.append({"cafe": c, "seconds": len(noise[c]) / 16000, "power_300_3400_hz": float(p[(fr >= 300) & (fr <= 3400)].sum() / p.sum()), **{s: f1["clean", c, s] for s in names}})
    write_csv(out / "cafes.csv", table)
    write_csv(out / "planned_comparisons.csv", cafe_tests({r["cafe"]: r for r in table}))
    # intervals: cafes and actors resampled together
    rng = np.random.default_rng(cfg["seed"])
    ia, ic = rng.integers(0, len(actors), (cfg["bootstrap"], len(actors))), rng.integers(0, len(CAFES), (cfg["bootstrap"], len(CAFES)))
    boot = lambda k: ev._f1_from_cm(cms[k][ia].sum(1))
    per = {s: np.array([boot(("clean", c, s)) for c in CAFES]) for s in names}
    mean = lambda s: per[s][ic, np.arange(cfg["bootstrap"])[:, None]].mean(1)
    ci = lambda x: {"low": float(np.percentile(x, 2.5)), "high": float(np.percentile(x, 97.5))}
    diff = [{"quantity": "mean over twelve cafes", "a": s, "b": "", "value": float(np.mean([r[s] for r in table])), **ci(mean(s))} for s in names]
    diff += [{"quantity": "mean over twelve cafes", "a": x, "b": z, "value": float(np.mean([r[x] - r[z] for r in table])), **ci(mean(x) - mean(z))} for x, z in PLANNED]
    stored = np.load(sp.ROOT / "results/development/specs/predictions.npz")
    for key, p in zip(stored["keys"], stored["predicted"]):
        f, c, s = str(key).split("|")
        if f in ("blur", "dark") and c in core and s in (FIRST, "w2v2_adaptive", "w2v2_audio_noisy"):
            cms[f, c, s] = np.stack([confusion_matrix(y[g == x], p[g == x].astype(int), labels=ev.LABELS) for x in actors])
    for f in ("blur", "dark"):
        for x, z in ((VOICES, "w2v2_audio_babble"), (VOICES, FIRST), ("w2v2_adaptive", FIRST), ("w2v2_adaptive", "w2v2_audio_noisy")):
            b = np.mean([boot((f, c, x)) - boot((f, c, z)) for c in sp.NOISE], 0)
            v = np.mean([ev._f1_from_cm(cms[f, c, x].sum(0)) - ev._f1_from_cm(cms[f, c, z].sum(0)) for c in sp.NOISE])
            diff.append({"quantity": f"{f}, mean over 18 conditions", "a": x, "b": z, "value": float(v), **ci(b)})
    write_csv(out / "bootstrap.csv", diff)
    r = spearmanr([t["power_300_3400_hz"] for t in table], [t[FIRST] for t in table])
    np.savez_compressed(out / "predictions.npz", keys=np.array(["|".join(k) for k in hard]), predicted=np.array(list(hard.values()), np.uint8), true=y.astype(np.uint8), actor=g.astype(np.uint8))
    sp.manifest(out, "cafes", {"seed": SEED, "spearman_speech_band_vs_first_recipe": {"rho": float(r.statistic), "p_descriptive": float(r.pvalue)}, "files": {p.name: pl.digest(p, "sha256") for p in sorted(Path(a.noise).glob("*.wav"))}})
    for n in ("summary", "cafes", "planned_comparisons", "bootstrap"):
        print((out / f"{n}.csv").read_text())
    print(r)


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.cafes")
    ap.add_argument("cmd", choices=("fetch", "features", "run"))
    for x in ("cache", "work", "model", "out", "sound", "noise"):
        ap.add_argument("--" + x)
    a = ap.parse_args()
    a.demand = None
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
