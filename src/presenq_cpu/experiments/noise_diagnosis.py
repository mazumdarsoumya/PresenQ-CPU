"""Protocol amendment 6: why the clean-trained audio model fails under mild white noise. Development actors only.

python -m presenq_cpu.experiments.noise_diagnosis --audio AUDIO.zip --cache rows.pkl --out results/development/noise_diagnosis
"""
import argparse
import io
import json
import pickle
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.augmentation.noise import add_noise
from presenq_cpu.experiments import features as ft
from presenq_cpu.utils.files import write_csv

LEVELS = (60, 50, 40, 30, 20, 10, 0)
PARTS = {"MFCC 0 (level)": ("mfcc_0_",), "MFCC 1 to 19 (spectral shape)": tuple(f"mfcc_{i}_" for i in range(1, 20)), "Centroid, roll-off, flatness": ("spec_",),
         "Energy": ("pros_energy",), "Pitch": ("pros_logf0",), "Duration and pause ratio": ("pros_duration", "pros_pause"), "All": ("mfcc_", "spec_", "pros_")}


def one(job):
    import librosa
    archive, member, seed = job
    with zipfile.ZipFile(archive) as z:
        y, _ = librosa.load(io.BytesIO(z.read(member)), sr=16000, mono=True)
    _, (a, b) = librosa.effects.trim(y, top_db=35, frame_length=ft.N_FFT, hop_length=ft.HOP)
    out = {"clean": ft.audio_features(y)}
    for db in LEVELS:
        out[f"snr{db}"] = ft.audio_features(add_noise(y, db, seed))
    n20 = add_noise(y, 20, seed)
    out["snr20_clean_limits"] = ft.audio_features(n20[a:b])
    noise = n20 - y
    ratio = lambda s, n: 10 * np.log10(np.mean(s.astype(float) ** 2) / np.mean(n.astype(float) ** 2))
    background = np.concatenate([y[:a], y[b:]])
    level = {"snr_whole_clip_db": ratio(y, noise), "snr_speech_part_db": ratio(y[a:b], noise[a:b]),
             "recording_speech_to_own_background_db": ratio(y[a:b], background) if background.size > 1600 and np.any(background) else np.nan,
             "seconds_whole": y.size / 16000, "seconds_trimmed_clean": out["clean"]["pros_duration"], "seconds_trimmed_20db": out["snr20"]["pros_duration"]}
    return out, level


def egemaps(job):
    import librosa
    import opensmile
    global SMILE
    if "SMILE" not in globals():
        SMILE = opensmile.Smile(opensmile.FeatureSet.eGeMAPSv02, opensmile.FeatureLevel.Functionals)
    archive, member, seed = job
    with zipfile.ZipFile(archive) as z:
        y, _ = librosa.load(io.BytesIO(z.read(member)), sr=16000, mono=True)
    return [SMILE.process_signal(s, 16000).to_numpy()[0] for s in (y, add_noise(y, 20, seed))]


def f1(y, pred):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, average="macro", labels=ev.LABELS, zero_division=0))


def main():
    ap = argparse.ArgumentParser()
    for x in ("audio", "cache", "out"):
        ap.add_argument("--" + x, required=True)
    a = ap.parse_args()
    cfg, out = json.loads(Path("configs/experiments/pilot.json").read_text()), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, _ = pickle.loads(Path(a.cache).read_bytes())
    assert not ev.held_out_actors(cfg["seed"], cfg["test_actors_per_sex"]) & {r["actor"] for r in rows}
    with zipfile.ZipFile(a.audio) as z:
        member = {ft.parse_name(m)["clip"]: m for m in z.namelist() if m.endswith(".wav")}
    jobs = [(a.audio, member[r["clip"]], cfg["seed"] + i) for i, r in enumerate(rows)]          # noise seeds of amendment 4
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(one, jobs, chunksize=16))
        ege = np.array(list(ex.map(egemaps, jobs, chunksize=16)))
    y, g = np.array([r["emotion"] for r in rows]), np.array([r["actor"] for r in rows])
    _, names = ev.matrix(rows, "audio")
    X = {c: np.array([[r[0][c][n] for n in names] for r in res]) for c in res[0][0]}
    assert np.allclose(X["clean"], ev.matrix(rows, "audio")[0])
    level = {k: np.array([r[1][k] for r in res]) for k in res[0][1]}
    write_csv(out / "levels_and_trimming.csv", [{"quantity": k, "median": float(np.nanmedian(v)), "p5": float(np.nanpercentile(v, 5)), "p95": float(np.nanpercentile(v, 95)), "clips": int(np.isfinite(v).sum())} for k, v in level.items()])

    tests = dict(X)
    for part, pre in PARTS.items():
        cols = np.array([n.startswith(pre) for n in names])
        for label, take in ((f"only noisy: {part}", cols), (f"only clean: {part}", ~cols)):
            tests[label] = np.where(take, X["snr20"], X["clean"])
    pred = {k: np.zeros(len(y), int) for k in [*tests, "trained at 20 dB, tested at 20 dB", "trained at 20 dB, tested clean", "eGeMAPS clean", "eGeMAPS snr20", "eGeMAPS trained at 20 dB, tested at 20 dB"]}
    shift, weight = np.zeros(len(names)), np.zeros(len(names))
    folds = list(ev.actor_folds(g, cfg["outer_folds"], cfg["seed"]))
    for tr, te in folds:
        m = ev.fit("lr", X["clean"][tr], y[tr], g[tr], cfg).best_estimator_
        for k, Z in tests.items():
            pred[k][te] = m.predict(Z[te])
        sd = X["clean"][tr].std(0)
        shift += np.where(sd > 0, (X["snr20"][te] - X["clean"][te]).mean(0) / np.where(sd > 0, sd, 1), 0) / len(folds)
        weight += np.abs(m[-1].coef_).mean(0) / len(folds)
        m = ev.fit("lr", X["snr20"][tr], y[tr], g[tr], cfg)
        pred["trained at 20 dB, tested at 20 dB"][te], pred["trained at 20 dB, tested clean"][te] = m.predict(X["snr20"][te]), m.predict(X["clean"][te])
        m = ev.fit("lr", ege[tr, 0], y[tr], g[tr], cfg)
        pred["eGeMAPS clean"][te], pred["eGeMAPS snr20"][te] = m.predict(ege[te, 0]), m.predict(ege[te, 1])
        pred["eGeMAPS trained at 20 dB, tested at 20 dB"][te] = ev.fit("lr", ege[tr, 1], y[tr], g[tr], cfg).predict(ege[te, 1])
    write_csv(out / "scores.csv", [{"condition": k, "macro_f1": f1(y, p), "share_of_most_predicted_class": float(np.bincount(p, minlength=9).max() / len(p)),
                                    "most_predicted_class": ft.EMOTIONS[np.bincount(p, minlength=9).argmax() - 1]} for k, p in pred.items()])
    order = np.argsort(-np.abs(shift))
    write_csv(out / "feature_shift_20db.csv", [{"feature": names[i], "mean_shift_in_training_sd": float(shift[i]), "mean_abs_coefficient": float(weight[i])} for i in order])
    for f in ("levels_and_trimming", "scores"):
        print((out / f"{f}.csv").read_text())
    print("\n".join((out / "feature_shift_20db.csv").read_text().splitlines()[:26]))


if __name__ == "__main__":
    main()
