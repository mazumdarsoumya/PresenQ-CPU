"""Part G of docs/protocol/specs_protocol.md: background talkers in training. Development actors only, CPU only.

python -m presenq_cpu.experiments.babble features --model M.onnx --sound DIR --speech speech_commands_test_set_v0.02.tar.gz --work DIR
python -m presenq_cpu.experiments.babble run      --cache PIPELINE_CACHE --work DIR --out results/development/specs_babble
"""
from __future__ import annotations

import argparse
import io
import json
import pickle
import re
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.augmentation.voices import LEVELS, SECONDS, SEED, TALKERS, talkers  # noqa: F401, other programs read these names through this module
from presenq_cpu.experiments import features as ft
from presenq_cpu.experiments import noise_aware as na
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.experiments import specs as sp
from presenq_cpu.experiments import w2v2 as wv

SHA256 = "cc2a00c1147c2254e9be3fa0f779d8c17421dc349b86366567a8edfa9acd51df"
KINDS = ("babble", "steady")
EXTRA = {k: tuple(f"{k}{s}" for s in LEVELS) for k in KINDS}
RESTAURANT = ["PRESTO_0", *(f"PRESTO_0_segment{i}" for i in range(1, 5))]
CONDS = ["clean", *sp.NOISE, *sp.SEGMENTS, sp.STATIONARY]
# (name, conditions, a, b): fixed before the run, one Holm family
PLANNED = [("restaurant 0 dB, five segments", RESTAURANT, "w2v2_early_babble", "w2v2_early_noisy"), ("restaurant 0 dB, five segments", RESTAURANT, "w2v2_early_babble", "w2v2_early_steady"),
           ("mean over 18 conditions", sp.NOISE, "w2v2_early_babble", "w2v2_early_noisy")]
RECORDING = None


def read_words(path) -> dict:
    """Words by speaker from the Speech Commands test set. Files without a speaker name are left out."""
    import librosa
    import soundfile as sf
    if pl.digest(path, "sha256") != SHA256:
        raise SystemExit("the speech archive differs from the one used")
    out = {}
    with tarfile.open(path) as t:
        files = {m.name: t.extractfile(m).read() for m in t if m.name.endswith(".wav")}      # in storage order, a gzip file is slow to rewind
        for name in sorted(files):
            hit = re.search(r"/([0-9a-f]+)_nohash_\d+\.wav$", name)
            if hit:
                y, sr = sf.read(io.BytesIO(files[name]), dtype="float32")
                assert sr == 16000
                y = librosa.effects.trim(y, top_db=25)[0].astype(float)
                if y.size >= 1600 and np.abs(y).max() > 1e-3:
                    out.setdefault(hit[1], []).append(y - y.mean())
    return out


def signals(clip, y, recording) -> dict:
    """Three copies with talkers and three with steady noise of the same spectrum, at the three training levels."""
    out = {}
    for s in LEVELS:
        out[f"babble{s}"] = na.mix(y, recording, s, na.rng_for(clip, f"babble{s}", SEED))
        n = sp.spectrum_noise(y.size, recording, na.rng_for(clip, f"steady{s}", SEED))
        out[f"steady{s}"] = (y + n * np.sqrt(np.mean(y.astype(float) ** 2) / (np.mean(n ** 2) * 10 ** (s / 10)))).astype(np.float32)
    return out


def _init(model, recording):
    global RECORDING
    wv.SESSION, RECORDING = wv.session(model), recording


def _clip(job):
    clip, y = job
    v = signals(clip, y, RECORDING)
    return clip, {"ours": {k: ft.audio_features(x) for k, x in v.items()}, "w2v2": {k: wv.embed(wv.SESSION, x) for k, x in v.items()}}


def cmd_features(a):
    if pl.digest(a.model, "sha256") != json.loads(wv.CONFIG.read_text())["model"]["onnx_sha256"]:
        raise SystemExit("the model differs from the one in the configuration")
    words = read_words(a.speech)
    rec = talkers(words)
    print(len(words), "speakers", sum(map(len, words.values())), "words", flush=True)
    part = Path(a.work) / "babble_audio"
    part.mkdir(exist_ok=True)
    (Path(a.work) / "babble_recording.pkl").write_bytes(pickle.dumps({"speakers": len(words), "words": sum(map(len, words.values())), "recording": rec}))
    with ProcessPoolExecutor(4, initializer=_init, initargs=(a.model, rec)) as ex:
        for p in sorted(Path(a.sound).glob("*.npz")):
            if int(p.stem) in pl.held_out(pl.config()):
                raise SystemExit("refused: test actor")
            f = part / f"{p.stem}.pkl"
            if not f.exists():
                z = np.load(p)
                f.with_suffix(".tmp").write_bytes(pickle.dumps(dict(ex.map(_clip, [(c, z[c]) for c in z.files]))))
                f.with_suffix(".tmp").rename(f)
                print("actor", p.stem, time.strftime("%T"), flush=True)


def fold_job(job):
    k, f, t, tr, te, d, cfg = job
    copies = sp.COPIES + EXTRA.get(t, ())
    A, r = np.vstack([d["A"][f][c][tr] for c in copies]), len(copies)
    y, g, V = np.tile(d["y"][tr], r), np.tile(d["g"][tr], r), d["V"][1]
    au, ea = ev.fit("lr", A, y, g, cfg), ev.fit("lr", np.hstack([A, np.tile(V[tr], (r, 1))]), y, g, cfg)
    out = {}
    for c in CONDS:
        X = d["A"][f][c][te]
        out[c, f"{f}_audio_{t}"], out[c, f"{f}_early_{t}"] = au.predict_proba(X), ea.predict_proba(np.hstack([X, V[te]]))
    return k, te, out, {f"{f}_{n}_{t}": float(m.best_params_["logisticregression__C"]) for n, m in (("audio", au), ("early", ea))}


def cmd_run(a):
    from sklearn.metrics import confusion_matrix

    from presenq_cpu.utils.files import write_csv
    d, cfg, out = sp.load(a), pl.config(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    new = {k: v for f in sorted((Path(a.work) / "babble_audio").glob("*.pkl")) for k, v in pickle.loads(f.read_bytes()).items()}
    for t in KINDS:
        for c in EXTRA[t]:
            d["A"]["ours"][c] = np.array([[new[r["clip"]]["ours"][c][n] for n in d["audio_names"]] for r in d["rows"]])
            d["A"]["w2v2"][c] = np.array([new[r["clip"]]["w2v2"][c] for r in d["rows"]]).astype(float)
    y, g = d["y"], d["g"]
    small = {"A": {f: {c: d["A"][f][c] for c in {*CONDS, *sp.COPIES, *EXTRA["babble"], *EXTRA["steady"]}} for f in wv.FRONT}, "V": {1: d["V"][1]}, "y": y, "g": g}
    folds = list(ev.actor_folds(g, cfg["outer_folds"], cfg["seed"]))
    jobs = [(k, f, t, tr, te, small, cfg) for f in ("w2v2", "ours") for t in KINDS for k, (tr, te) in enumerate(folds)]
    P, C = {}, {}
    with ProcessPoolExecutor(4) as ex:
        for k, te, o, c in ex.map(fold_job, jobs):
            for key, p in o.items():
                P.setdefault(key, np.zeros((len(y), 8)))[te] = p
            C.setdefault(str(k), {}).update(c)
    hard = {k: ev.LABELS[p.argmax(1)] for k, p in P.items()}
    # reference systems: labels stored by part B, nothing refitted
    old = np.load(sp.ROOT / "results/development/specs/predictions.npz")
    assert (old["true"] == y).all() and (old["actor"] == g).all()
    ref = ("visual", *(f"{f}_{k}_{t}" for f in wv.FRONT for k in ("audio", "early") for t in ("clean", "noisy")))
    for key, p in zip(old["keys"], old["predicted"]):
        film, c, s = str(key).split("|")
        if film == "clean" and c in CONDS and s in ref:
            hard[c, s] = p.astype(int)
    systems, actors = list(dict.fromkeys([*ref, *(s for _, s in P)])), np.unique(g)
    cms = {k: np.stack([confusion_matrix(y[g == x], v[g == x], labels=ev.LABELS) for x in actors]) for k, v in hard.items()}
    pooled = {k: float(ev._f1_from_cm(v.sum(0))) for k, v in cms.items()}
    pick = np.random.default_rng(cfg["seed"]).integers(0, len(actors), (cfg["bootstrap"], len(actors)))
    boot = lambda k: ev._f1_from_cm(cms[k][pick].sum(1))
    rows = []
    for s in systems:
        n = [pooled[c, s] for c in sp.NOISE]
        zero = [pooled[c, s] for c in sp.NOISE if c.endswith("_0")]
        rows.append({"system": s, "clean": pooled["clean", s], "noise_mean": np.mean(n), "noise_0db_mean": np.mean(zero), "worst": min(n), "worst_condition": sp.NOISE[int(np.argmin(n))], "conditions_above_vision": int(sum(v > pooled[c, "visual"] for v, c in zip(n, sp.NOISE))),
                     "restaurant_0db": pooled["PRESTO_0", s], "restaurant_0db_five_segments": np.mean([pooled[c, s] for c in RESTAURANT]), "restaurant_steady": pooled[sp.STATIONARY, s]})
    write_csv(out / "summary.csv", rows)
    write_csv(out / "macro_f1_by_condition.csv", [{"sound": c, **{s: pooled[c, s] for s in systems}} for c in CONDS])
    per = lambda cs, s: np.mean([ev._f1_from_cm(cms[c, s]) for c in cs], 0)
    table = {}
    for i, (n, cs, x, z) in enumerate(PLANNED):
        table |= {f"{i}|{x}": per(cs, x), f"{i}|{z}": per(cs, z)}
    res = ev.compare(table, [(f"{i}|{x}", f"{i}|{z}") for i, (_, _, x, z) in enumerate(PLANNED)])
    write_csv(out / "planned_comparisons.csv", [{"outcome": PLANNED[int(r["a"][0])][0], **r, "a": r["a"][2:], "b": r["b"][2:]} for r in res])
    diff = []
    for f in wv.FRONT:
        for n, cs in (("clean", ["clean"]), ("mean over 18 conditions", sp.NOISE), ("restaurant 0 dB, five segments", RESTAURANT)):
            for x, z in ((f"{f}_early_babble", f"{f}_early_noisy"), (f"{f}_early_babble", f"{f}_early_steady"), (f"{f}_early_steady", f"{f}_early_noisy"), (f"{f}_early_babble", "visual"), ("w2v2_early_babble", "ours_early_noisy"), ("w2v2_early_babble", "ours_early_babble")):
                b = np.mean([boot((c, x)) - boot((c, z)) for c in cs], 0)
                if f == "w2v2" or not x.startswith("w2v2"):
                    diff.append({"outcome": n, "a": x, "b": z, "difference": float(np.mean([pooled[c, x] - pooled[c, z] for c in cs])), "low": float(np.percentile(b, 2.5)), "high": float(np.percentile(b, 97.5))})
    write_csv(out / "bootstrap_differences.csv", diff)
    np.savez_compressed(out / "predictions.npz", keys=np.array(["|".join(k) for k in P]), predicted=np.array([hard[k] for k in P], np.uint8), true=y.astype(np.uint8), actor=g.astype(np.uint8))
    info = pickle.loads((Path(a.work) / "babble_recording.pkl").read_bytes())
    sp.manifest(out, "babble", {"chosen_C": C, "speech_archive_sha256": SHA256, "speakers": info["speakers"], "words": info["words"], "seed": SEED})
    for n in ("summary", "planned_comparisons", "bootstrap_differences"):
        print((out / f"{n}.csv").read_text())


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.babble")
    ap.add_argument("cmd", choices=("features", "run"))
    for x in ("cache", "work", "model", "out", "sound", "speech"):
        ap.add_argument("--" + x)
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
