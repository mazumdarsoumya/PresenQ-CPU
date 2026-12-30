"""Experiments of docs/protocol/specs_protocol.md (cpu-v1-specs-1). Development actors only, CPU only.

W="--cache PIPELINE_CACHE --work NOISE_WORK --model wav2vec.onnx --landmarker M.task"
python -m presenq_cpu.experiments.specs bench $W --out results/development/specs            part A, nothing else may run
python -m presenq_cpu.experiments.specs memory $W --out results/development/specs           part A, peak memory
python -m presenq_cpu.experiments.specs audio $W --sound DIR --demand DIR              new noise segments, untrimmed features
python -m presenq_cpu.experiments.specs fetch --videos DIR                             development videos by byte range, CRC checked
python -m presenq_cpu.experiments.specs video $W --videos DIR                          every 2nd frame, blur, dark
python -m presenq_cpu.experiments.specs fit   $W                                       models of all six folds
python -m presenq_cpu.experiments.specs score $W --out results/development/specs            parts B to F
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.augmentation.noise import spectrum_noise
from presenq_cpu.augmentation.video import degrade
from presenq_cpu.benchmarking.memory import peak_mb
from presenq_cpu.experiments import features as ft
from presenq_cpu.experiments import noise_aware as na
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.experiments import w2v2 as wv
from presenq_cpu.fusion.gates import adaptive, adaptive_inputs, fit_adaptive  # noqa: F401, other programs read these names through this module
from presenq_cpu.utils.paths import ROOT  # noqa: F401

SEED = 20261229
STRIDES = (1, 2, 4)
COPIES = ("clean", "train0", "train1", "train2")
PLACES = ("OMEETING", "PCAFETER", "OOFFICE", "DLIVING", "PRESTO", "PSTATION")
NOISE = [f"{p}_{s}" for p in PLACES for s in (20, 10, 0)]
SEGMENTS = [f"PRESTO_0_segment{i}" for i in range(1, 5)] + [f"{p}_0_segment1" for p in PLACES if p != "PRESTO"]
STATIONARY = "PRESTO_0_stationary"


def cmd_worker(a):
    import psutil
    born = psutil.Process().create_time()
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: a.cores])
    import cv2
    model, na_, nv = pickle.loads(Path(a.classifier).read_bytes())
    ref = pickle.loads(Path(a.reference).read_bytes())
    cv2.setNumThreads(a.cores)
    if a.front == "w2v2":
        s = wv.session(a.model, a.cores)
        assert s.get_providers() == ["CPUExecutionProvider"]
        audio = lambda y: wv.embed(s, y)
    else:
        def audio(y):
            f = ft.audio_features(y)
            return np.array([f[n] for n in na_])
    clips, rec, cold, gap = sorted(Path(a.cache, "bench").glob("*.mp4")), [], None, [0.0, 0.0]
    for i, p in enumerate(clips[:2] + clips):
        t = [time.perf_counter()]
        y = pl.decode_audio(str(p))
        t.append(time.perf_counter())
        xa = audio(y)
        t.append(time.perf_counter())
        track, names = pl.track_face(str(p), a.landmarker, a.stride)
        t.append(time.perf_counter())
        fv = pl.face_functionals(track, names)
        xv = np.array([fv[n] for n in nv])
        model.predict_proba(np.r_[xa, xv][None])
        t.append(time.perf_counter())
        cold = cold or time.time() - born
        if i >= 2:
            rec.append([*np.diff(t), t[-1] - t[0], y.size / 16000])
            gap[0] = max(gap[0], float(np.abs(xa - ref[p.name]["audio"]).max()))
            if a.stride in ref[p.name]:
                gap[1] = max(gap[1], float(np.abs(xv - ref[p.name][a.stride]).max()))
    print(json.dumps({"front_end": a.front, "cores": a.cores, "stride": a.stride, "cold_start_ms": 1000 * cold, "peak_rss_mb": peak_mb(),
                      "audio_feature_gap": gap[0], "visual_feature_gap": gap[1], "clips": [p.name for p in clips], "ms": (1000 * np.array(rec)[:, :5]).tolist(), "seconds": np.array(rec)[:, 5].tolist()}))


def prepare(a, tmp) -> dict:
    """Noisy-trained classifiers on all development clips and the stored features of the benchmark clips. Returns sizes."""
    pcfg = pl.config()
    if pl.digest(a.model, "sha256") != json.loads(wv.CONFIG.read_text())["model"]["onnx_sha256"] or pl.digest(a.landmarker, "sha256") != pcfg["landmarker_sha256"]:
        raise SystemExit("a model file differs from the one in the configuration")
    d = load(a)
    size = {"face_model_mb": Path(a.landmarker).stat().st_size / 1e6, "speech_model_mb": Path(a.model).stat().st_size / 1e6}
    name = lambda r: f"01-{r['clip']}.mp4"
    bench = {p.name for p in Path(a.cache, "bench").glob("*.mp4")}
    for f in wv.FRONT:
        X = np.hstack([np.vstack([d["A"][f][c] for c in COPIES]), np.tile(d["V"][1], (4, 1))])
        m = ev.fit("lr", X, np.tile(d["y"], 4), np.tile(d["g"], 4), pcfg).best_estimator_
        Path(tmp, f + ".pkl").write_bytes(pickle.dumps((m, d["audio_names"], d["visual_names"])))
        size[f + "_classifier_kb"] = Path(tmp, f + ".pkl").stat().st_size / 1024
        Path(tmp, f + "_ref.pkl").write_bytes(pickle.dumps({name(r): {"audio": d["A"][f]["clean"][i], 1: d["V"][1][i], 4: d["V"][4][i]} for i, r in enumerate(d["rows"]) if name(r) in bench}))
    return size


def run_worker(a, tmp, f, n, s) -> dict:
    env = os.environ | {v: str(n) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "presenq_cpu.experiments.specs", "worker", "--cache", a.cache, "--landmarker", a.landmarker, "--model", a.model, "--classifier", str(Path(tmp, f + ".pkl")),
                        "--reference", str(Path(tmp, f + "_ref.pkl")), "--front", f, "--cores", str(n), "--stride", str(s)], env=env, capture_output=True, text=True, cwd=ROOT)
    if r.returncode:
        raise SystemExit(r.stderr[-2000:])
    return json.loads(r.stdout.strip().splitlines()[-1])


def cmd_memory(a):
    """Peak memory only. Added after the timing run, whose memory column was wrong (see peak_mb)."""
    from presenq_cpu.utils.files import write_csv
    jobs = [(f, n, s) for f in wv.FRONT for n in (1, 4) for s in STRIDES]
    with tempfile.TemporaryDirectory() as tmp:
        prepare(a, tmp)
        with ThreadPoolExecutor(2) as ex:
            res = list(ex.map(lambda j: run_worker(a, tmp, *j), jobs))
    write_csv(Path(a.out) / "bench_memory.csv", [{"front_end": f, "cores": n, "stride": s, "peak_rss_mb": r["peak_rss_mb"]} for (f, n, s), r in zip(jobs, res)])


def cmd_bench(a):
    from presenq_cpu.utils.files import cpu_model, write_csv
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        size = prepare(a, tmp)
        runs, order = [], random.Random(SEED)
        for rep in range(3):
            jobs = [(f, n, s) for f in wv.FRONT for n in (1, 4) for s in STRIDES]
            order.shuffle(jobs)
            for f, n, s in jobs:
                load1 = os.getloadavg()[0]
                r = run_worker(a, tmp, f, n, s)
                runs.append({"repeat": rep, "load_before": load1, **r})
                print(rep, f, n, s, round(float(np.median(np.array(runs[-1]["ms"])[:, 4]))), "ms", flush=True)
    assert all(r["audio_feature_gap"] <= (1e-9 if r["front_end"] == "ours" else 1e-3) and r["visual_feature_gap"] <= 1e-9 for r in runs), "features differ from the stored ones"
    write_csv(out / "bench_clips.csv", [{"repeat": r["repeat"], "front_end": r["front_end"], "cores": r["cores"], "stride": r["stride"], "clip": c, "clip_s": s, **dict(zip(("audio_decode_ms", "audio_features_ms", "video_ms", "face_features_and_classifier_ms", "total_ms"), m))}
                                        for r in runs for c, s, m in zip(r["clips"], r["seconds"], r["ms"])])
    table = []
    for f in wv.FRONT:
        for n in (1, 4):
            for s in STRIDES:
                R = [r for r in runs if (r["front_end"], r["cores"], r["stride"]) == (f, n, s)]
                m, sec = np.vstack([r["ms"] for r in R]), np.concatenate([r["seconds"] for r in R])
                med = [float(np.median(np.array(r["ms"])[:, 4])) for r in R]
                table.append({"front_end": f, "cores": n, "stride": s, "timings": len(m), "mean_ms": m[:, 4].mean(), "p50_ms": np.median(m[:, 4]), "p95_ms": np.percentile(m[:, 4], 95), "p50_lowest_repeat": min(med), "p50_highest_repeat": max(med),
                              "real_time_factor": m[:, 4].sum() / 1000 / sec.sum(), "worst_clip_rtf": (m[:, 4] / 1000 / sec).max(), "video_seconds_per_second": sec.sum() / (m[:, 4].sum() / 1000), "audio_decode_ms": m[:, 0].mean(), "audio_features_ms": m[:, 1].mean(),
                              "video_ms": m[:, 2].mean(), "face_features_and_classifier_ms": m[:, 3].mean(), "cold_start_ms": np.median([r["cold_start_ms"] for r in R]), "audio_feature_gap": max(r["audio_feature_gap"] for r in R)})
    write_csv(out / "bench.csv", table)
    manifest(out, "bench", {"cpu": cpu_model(), "logical_cpus": os.cpu_count(), "kernel": os.uname().release, "sizes": size, "load_before_each_run": [r["load_before"] for r in runs]})


# ---------- features ----------
def untrimmed(y) -> dict:
    """Our features without silence trimming."""
    from unittest.mock import patch
    with patch("librosa.effects.trim", lambda v, **k: (v, None)):
        return ft.audio_features(y)


def new_signals(clip, y) -> dict:
    out = {}
    for s in SEGMENTS:
        place, _, tag = s.split("_")
        out[s] = na.mix(y, na.NOISE[place], 0, na.rng_for(clip, tag + place, SEED))
    r = na.rng_for(clip, "stationaryPRESTO", SEED)
    n = spectrum_noise(y.size, na.NOISE["PRESTO"], r)
    out[STATIONARY] = (y + n * np.sqrt(np.mean(y.astype(float) ** 2) / np.mean(n ** 2))).astype(np.float32)
    return out


def _clip(job):
    clip, y = job
    old, new = wv.signals(clip, y, *wv.configs()), new_signals(clip, y)
    return clip, {"quality": {k: na.quality(v) for k, v in {**old, **new}.items()}, "ours": {k: ft.audio_features(v) for k, v in new.items()},
                  "ours_full": {k: untrimmed(v) for k, v in old.items()}, "w2v2": {k: wv.embed(wv.SESSION, v) for k, v in new.items()}}


def cmd_audio(a):
    part = Path(a.work) / "specs_audio"
    part.mkdir(exist_ok=True)
    with ProcessPoolExecutor(4, initializer=wv._init, initargs=(a.model, a.demand)) as ex:
        for p in sorted(Path(a.sound).glob("*.npz")):
            if int(p.stem) in pl.held_out(pl.config()):
                raise SystemExit("refused: test actor")
            f = part / f"{p.stem}.pkl"
            if not f.exists():
                z = np.load(p)
                f.with_suffix(".tmp").write_bytes(pickle.dumps(dict(ex.map(_clip, [(c, z[c]) for c in z.files]))))
                f.with_suffix(".tmp").rename(f)
                print("actor", p.stem, time.strftime("%T"), flush=True)


def cmd_fetch(a):
    import struct
    import zipfile

    from presenq_cpu.utils.remote import Remote
    want, folder = json.loads((ROOT / "data/manifests/ravdess_video_crc.json").read_text())["files"], Path(a.videos)
    folder.mkdir(parents=True, exist_ok=True)

    def one(job):
        r, i = job
        name = Path(i.filename).name
        p = folder / name
        if p.exists() and p.stat().st_size == want[name][0]:
            return
        for wait in (2, 5, 15, 0):
            try:
                with r._get(f"bytes={i.header_offset}-{i.header_offset + 30 + 600 + i.compress_size}") as h:
                    raw = h.read()
                skip = 30 + sum(struct.unpack("<HH", raw[26:30]))
                body = raw[skip:skip + i.compress_size]
                data = body if i.compress_type == 0 else zlib.decompress(body, -15)
                if [len(data), zlib.crc32(data)] == want[name]:
                    p.with_suffix(".part").write_bytes(data)
                    p.with_suffix(".part").rename(p)
                    return
            except OSError:
                pass
            time.sleep(wait)
        raise SystemExit(f"{name}: could not be fetched with the published checksum")
    for actor in sorted({int(n[18:20]) for n in want}):
        if actor in pl.held_out(pl.config()):
            raise SystemExit("refused: test actor")
        r = Remote(f"https://zenodo.org/api/records/1188976/files/Video_Speech_Actor_{actor:02d}.zip/content")
        with zipfile.ZipFile(r) as z:
            jobs = [(r, i) for i in z.infolist() if Path(i.filename).name in want]
        assert len(jobs) == 60
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(one, jobs))
        print("actor", actor, time.strftime("%T"), flush=True)


def track_versions(path: str, model: str, clip: str) -> dict:
    """The tracker of the pipeline on every 2nd frame, on blurred and on dark frames, decoding once."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    cv2.setNumThreads(1)
    make = lambda: vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model), delegate=BaseOptions.Delegate.CPU), running_mode=vision.RunningMode.VIDEO,
                                                                                          output_face_blendshapes=True, output_facial_transformation_matrixes=True))
    kinds, names, i, rng = ("stride2", "blur", "dark"), None, -1, na.rng_for(clip, "dark", SEED)
    lm, rows, cap = {k: make() for k in kinds}, {k: [] for k in kinds}, cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (640, round(h * 640 / w)))
        for k in kinds:
            if k == "stride2" and i % 2:
                continue
            rgb = cv2.cvtColor(small if k == "stride2" else degrade(small, k, rng), cv2.COLOR_BGR2RGB)
            r = lm[k].detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
            if r.face_blendshapes:
                names = names or [b.category_name for b in r.face_blendshapes[0]]
                rows[k].append(np.r_[[b.score for b in r.face_blendshapes[0]], np.ravel(r.facial_transformation_matrixes[0])])
            else:
                rows[k].append(None)
    for x in lm.values():
        x.close()
    out = {}
    for k in kinds:
        found = sum(r is not None for r in rows[k])
        out[k] = None if found < 3 else pl.face_functionals(np.array([np.full(len(names) + 16, np.nan) if r is None else r for r in rows[k]]), names)
    return out


def _video(job):
    name, folder, model = job
    clip = Path(name).stem[3:]
    return clip, track_versions(str(Path(folder) / name), model, clip)


def cmd_video(a):
    part = Path(a.work) / "specs_video"
    part.mkdir(exist_ok=True)
    names = sorted(json.loads((ROOT / "data/manifests/ravdess_video_crc.json").read_text())["files"])
    with ProcessPoolExecutor(4) as ex:
        for actor in sorted({n[18:20] for n in names}):
            f = part / f"{actor}.pkl"
            if not f.exists():
                f.with_suffix(".tmp").write_bytes(pickle.dumps(dict(ex.map(_video, [(n, a.videos, a.landmarker) for n in names if n[18:20] == actor]))))
                f.with_suffix(".tmp").rename(f)
                print("actor", actor, time.strftime("%T"), flush=True)


# ---------- models and scores ----------
def load(a) -> dict:
    """Everything already computed, in the clip order of the pipeline."""
    work, pcfg = Path(a.work), pl.config()
    rows = pl.load_rows(a.cache, pcfg)
    g = np.array([r["actor"] for r in rows])
    assert not pl.held_out(pcfg) & set(g.tolist())
    read = lambda p: pickle.loads((work / p).read_bytes())
    parts = lambda p: {k: v for f in sorted((work / p).glob("*.pkl")) for k, v in pickle.loads(f.read_bytes()).items()}
    first, second, emb = read("audio_versions.pkl"), read("audio_new_noise.pkl"), parts("w2v2_parts")
    names = ev.matrix(rows, "audio")[1]
    vec = lambda get: np.array([[f[n] for n in names] for f in (get(r["clip"]) for r in rows)])
    versions = [*COPIES, *NOISE]
    d = {"rows": rows, "y": np.array([r["emotion"] for r in rows]), "g": g, "audio_names": names, "visual_names": ev.matrix(rows, "face")[1],
         "A": {"ours": {v: vec(lambda c: (first[c] if v in first[c] else second[c])[v]) for v in versions}, "w2v2": {v: np.array([emb[r["clip"]][v] for r in rows]).astype(float) for v in versions}},
         "V": {1: ev.matrix(rows, "face")[0], 4: ev.matrix([{**r, "face": r["face_stride4"]} for r in rows], "face")[0]}, "conf": {"clean": np.array([r["face"]["conf"] for r in rows])}}
    extra = parts("specs_audio")
    if len(extra) == len(rows):
        d["Q"] = {v: np.array([extra[r["clip"]]["quality"][v] for r in rows]) for v in [*versions, *SEGMENTS, STATIONARY]}
        d["A"]["ours_full"] = {v: vec(lambda c: extra[c]["ours_full"][v]) for v in versions}
        for v in [*SEGMENTS, STATIONARY]:
            d["A"]["ours"][v], d["A"]["w2v2"][v] = vec(lambda c: extra[c]["ours"][v]), np.array([extra[r["clip"]]["w2v2"][v] for r in rows]).astype(float)
    film = parts("specs_video")
    if len(film) == len(rows):
        take = lambda k: np.array([[np.nan] * len(d["visual_names"]) if film[r["clip"]][k] is None else [film[r["clip"]][k][n] for n in d["visual_names"]] for r in rows])
        d["V"] |= {2: take("stride2"), "blur": take("blur"), "dark": take("dark")}
        for k in ("blur", "dark"):
            d["conf"][k] = np.array([0.0 if film[r["clip"]][k] is None else film[r["clip"]][k]["conf"] for r in rows])
    return d


def fold_fit(job):
    from sklearn.base import clone
    k, tr, te, d, cfg = job
    y, g, V = d["y"][tr], d["g"][tr], d["V"]
    fit = lambda X, r: ev.fit("lr", X, np.tile(y, r), np.tile(g, r), cfg)
    stack = lambda f, r: np.vstack([d["A"][f][c][tr] for c in COPIES[:r]])
    m = {"visual": fit(V[1][tr], 1)}
    for f in d["A"]:
        for t, r in (("clean", 1), ("noisy", 4)):
            m[f"{f}_audio_{t}"], m[f"{f}_early_{t}"] = fit(stack(f, r), r), fit(np.hstack([stack(f, r), np.tile(V[1][tr], (r, 1))]), r)
    for s in (2, 4):
        if s in V:
            for f in wv.FRONT:
                m[f"{f}_early_noisy_stride{s}"] = fit(np.hstack([stack(f, 4), np.tile(V[s][tr], (4, 1))]), 4)
    w = {n: float(np.exp(-ev.inner_log_loss(m[n], X, np.tile(y, r), np.tile(g, r), cfg))) for n, X, r in [("visual", V[1][tr], 1)] + [(f"{f}_audio_{t}", stack(f, r), r) for f in wv.FRONT for t, r in (("clean", 1), ("noisy", 4))]}
    gates, n = {}, len(tr)
    pv = np.zeros((4 * n, 8))
    folds = list(ev.actor_folds(g, cfg["inner_folds"], 0))
    four = lambda ix: np.concatenate([ix + n * c for c in range(4)])
    for p, q in folds:
        pv[four(q)] = np.tile(clone(m["visual"].best_estimator_).fit(V[1][tr][p], y[p]).predict_proba(V[1][tr][q]), (4, 1))
    qual = np.concatenate([d["Q"][c][tr] for c in COPIES])
    for f in wv.FRONT:
        A, pa = stack(f, 4), np.zeros((4 * n, 8))
        for p, q in folds:
            pa[four(q)] = clone(m[f"{f}_audio_noisy"].best_estimator_).fit(A[four(p)], np.tile(y, 4)[four(p)]).predict_proba(A[four(q)])
        gates[f] = {"quality": na.fit_gate(pa, pv, np.tile(y, 4), qual), "adaptive": fit_adaptive(pa, pv, np.tile(y, 4), qual)}
    return k, {"te": te, "models": {s: e.best_estimator_ for s, e in m.items()}, "C": {s: float(e.best_params_["logisticregression__C"]) for s, e in m.items()}, "weights": w, "gates": gates, "visual_mean": V[1][tr].mean(0)}


def cmd_fit(a):
    d, cfg = load(a), pl.config()
    if "Q" not in d or 2 not in d["V"]:
        raise SystemExit("run audio and video first")
    jobs = [(k, tr, te, d, cfg) for k, (tr, te) in enumerate(ev.actor_folds(d["g"], cfg["outer_folds"], cfg["seed"]))]
    with ProcessPoolExecutor(3) as ex:
        res = dict(ex.map(fold_fit, jobs))
    (Path(a.work) / "specs_models.pkl").write_bytes(pickle.dumps(res))
    for k in sorted(res):
        print(k, {f: {n: np.round(t, 2).tolist() for n, t in v.items()} for f, v in res[k]["gates"].items()})


def predict(b, d, te, cond: str, film: str = "clean") -> dict:
    """Class probabilities of every system for the clips `te`, one sound condition and one picture condition."""
    m, V = b["models"], (d["V"][1] if film == "clean" else d["V"][film])[te].copy()
    lost = np.isnan(V).any(1)
    V[lost] = b["visual_mean"]
    conf = d["conf"][film][te][:, None]
    pv = m["visual"].predict_proba(V)
    out = {"visual": pv}
    for f in d["A"]:
        if cond not in d["A"][f]:
            continue
        A = d["A"][f][cond][te]
        both = np.hstack([A, V])
        for t in ("clean", "noisy"):
            pa = out[f"{f}_audio_{t}"] = m[f"{f}_audio_{t}"].predict_proba(A)
            out[f"{f}_early_{t}"] = m[f"{f}_early_{t}"].predict_proba(both)
            if f in wv.FRONT:
                wa, wb = b["weights"][f"{f}_audio_{t}"], b["weights"]["visual"] * conf
                out[f"{f}_mean_{t}"], out[f"{f}_reliability_{t}"] = (pa + pv) / 2, (wa * pa + wb * pv) / (wa + wb)
        if f in wv.FRONT:
            q = d["Q"][cond][te]
            out[f"{f}_select"] = np.where((pa.max(1) >= pv.max(1))[:, None], pa, pv)
            for n, w in (("quality", na.gate(b["gates"][f]["quality"], q)), ("adaptive", adaptive(b["gates"][f]["adaptive"], pa, pv, q))):
                out[f"{f}_{n}"] = w[:, None] * pa + (1 - w[:, None]) * pv
                out[f"weight:{f}_{n}"] = np.tile(w[:, None], (1, 8))
            if film == "clean":
                for s in (2, 4):
                    out[f"{f}_early_noisy_stride{s}"] = m[f"{f}_early_noisy_stride{s}"].predict_proba(np.hstack([A, d["V"][s][te]]))
    return out


def manifest(out, part, extra):
    from importlib.metadata import version
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    (out / f"manifest_{part}.json").write_text(json.dumps({"protocol": "cpu-v1-specs-1", "part": part, "git_commit": git, "platform": "development container (not Kaggle)", "created_utc": time.strftime("%FT%TZ", time.gmtime()),
        "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "librosa", "onnxruntime", "mediapipe", "opencv-python-headless", "av")}, **extra, "sha256": {p.name: pl.digest(p, "sha256") for p in sorted(out.glob("*.csv"))}}, indent=2) + "\n")


def cmd_score(a):
    from sklearn.metrics import confusion_matrix

    from presenq_cpu.utils.files import write_csv
    d, cfg, out = load(a), pl.config(), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fits, y, g = pickle.loads((Path(a.work) / "specs_models.pkl").read_bytes()), d["y"], d["g"]
    actors, core = np.unique(g), ["clean", *NOISE]
    P = {}
    for film, conds in (("clean", [*core, *SEGMENTS, STATIONARY]), ("blur", core), ("dark", core)):
        for c in conds:
            for b in fits.values():
                for s, p in predict(b, d, b["te"], c, film).items():
                    P.setdefault((film, c, s), np.zeros((len(y), 8)))[b["te"]] = p
    W = {k: v[:, 0] for k, v in P.items() if k[2].startswith("weight:")}
    P = {k: v for k, v in P.items() if not k[2].startswith("weight:")}
    systems = [s for f, c, s in P if (f, c) == ("clean", "clean")]
    hard = {k: ev.LABELS[p.argmax(1)] for k, p in P.items()}
    cms = {k: np.stack([confusion_matrix(y[g == x], v[g == x], labels=ev.LABELS) for x in actors]) for k, v in hard.items()}
    pooled = {k: float(ev._f1_from_cm(v.sum(0))) for k, v in cms.items()}
    # the systems of amendment 10 must come out as stored
    import csv
    for r in csv.DictReader(open(ROOT / "results/development/w2v2/main/macro_f1_by_condition.csv")):
        for s, v in r.items():
            if s != "condition":
                assert abs(pooled["clean", r["condition"], s] - float(v)) < 1e-6, (r["condition"], s)
    pick = np.random.default_rng(cfg["seed"]).integers(0, len(actors), (cfg["bootstrap"], len(actors)))
    boot = lambda k: ev._f1_from_cm(cms[k][pick].sum(1))
    ci = lambda b: (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))

    def table(film):
        rows = []
        for s in systems:
            if (film, "clean", s) not in pooled:
                continue
            n = [pooled[film, c, s] for c in NOISE]
            B = np.array([boot((film, c, s)) for c in NOISE])
            bc = boot((film, "clean", s))
            rows.append({"system": s, "clean": pooled[film, "clean", s], "clean_low": ci(bc)[0], "clean_high": ci(bc)[1], "clean_accuracy": float(np.mean(hard[film, "clean", s] == y)), "noise_mean": float(np.mean(n)), "noise_low": ci(B.mean(0))[0], "noise_high": ci(B.mean(0))[1],
                         "noise_median": float(np.median(n)), "worst": min(n), "worst_condition": NOISE[int(np.argmin(n))], "worst_low": ci(B.min(0))[0], "worst_high": ci(B.min(0))[1], "conditions_above_vision": int(sum(v > pooled[film, c, "visual"] for v, c in zip(n, NOISE)))})
        return rows
    write_csv(out / "summary.csv", table("clean"))
    for film in ("blur", "dark"):
        write_csv(out / f"summary_{film}.csv", table(film))
    write_csv(out / "macro_f1_by_condition.csv", [{"picture": f, "sound": c, **{s: pooled.get((f, c, s), "") for s in systems}} for f, c in dict.fromkeys((f, c) for f, c, _ in P)])

    def quality_of(film, conds, s):
        p, t = np.vstack([P[film, c, s] for c in conds]), np.tile(y, len(conds))
        q = p[np.arange(len(t)), t - 1]
        return {"ece": ev.ece(t, p), "nll": float(-np.log(np.maximum(q, 1e-15)).mean()), "brier": float(((p - np.eye(8)[t - 1]) ** 2).sum(1).mean()), "mean_confidence": float(p.max(1).mean()), "accuracy": float(np.mean(ev.LABELS[p.argmax(1)] == t))}
    write_csv(out / "calibration.csv", [{"system": s, "sound": n, **quality_of("clean", cs, s)} for s in systems for n, cs in (("clean", ["clean"]), ("noise", NOISE), ("noise_0db", [c for c in NOISE if c.endswith("_0")]))])
    # the two comparisons fixed in advance
    per = {s: np.mean([ev._f1_from_cm(cms["clean", c, s]) for c in NOISE], 0) for s in systems}
    write_csv(out / "planned_comparisons.csv", ev.compare(per, [(f"{f}_adaptive", f"{f}_early_noisy") for f in ("w2v2", "ours")]))
    write_csv(out / "per_actor_noise.csv", [{"actor": int(x), **{s: float(v[i]) for s, v in per.items()}} for i, x in enumerate(actors)])
    write_csv(out / "gate_weights.csv", [{"sound": c, "median_level_contrast_db": float(np.median(d["Q"][c])), **{s.removeprefix("weight:"): float(W["clean", c, s].mean()) for f, c2, s in W if (f, c2) == ("clean", c)}} for c in [*core, *SEGMENTS, STATIONARY]])
    # intervals over actors for chosen differences
    diff = []
    B = lambda f, c, s: boot((f, c, s))
    def add(name, f, conds, s1, s2, how=np.mean):
        x = how(np.array([B(f, c, s1) for c in conds]), 0) - how(np.array([B(f, c, s2) for c in conds]), 0)
        v = how([pooled[f, c, s1] for c in conds]) - how([pooled[f, c, s2] for c in conds])
        diff.append({"quantity": name, "picture": f, "a": s1, "b": s2, "difference": float(v), "low": ci(x)[0], "high": ci(x)[1]})
    o, w2 = "ours_early_noisy", "w2v2_early_noisy"
    add("restaurant 0 dB, stored segment", "clean", ["PRESTO_0"], o, w2)
    add("restaurant 0 dB, mean of five segments", "clean", ["PRESTO_0", *SEGMENTS[:4]], o, w2)
    add("restaurant 0 dB, stored segment", "clean", ["PRESTO_0"], w2, "visual")
    add("mean over 18 conditions", "clean", NOISE, o, w2)
    add("worst of 18 conditions, chosen anew in every resample", "clean", NOISE, o, w2, np.min)
    for f in ("blur", "dark"):
        for s in (o, w2):
            add("clean sound", f, ["clean"], s, "visual")
            add("mean over 18 conditions", f, NOISE, s, "visual")
            add("mean over 18 conditions", f, NOISE, s, s.replace("early", "audio"))
    write_csv(out / "bootstrap_differences.csv", diff)
    np.savez_compressed(out / "predictions.npz", keys=np.array(["|".join(k) for k in hard]), predicted=np.array(list(hard.values()), np.uint8), true=y.astype(np.uint8), actor=g.astype(np.uint8), clip=np.array([r["clip"] for r in d["rows"]]))
    keep = [k for k in P if k[0] == "clean" and k[1] in core and k[2] in ("visual", o, w2, "ours_audio_noisy", "w2v2_audio_noisy")]
    np.savez_compressed(out / "probabilities.npz", keys=np.array(["|".join(k) for k in keep]), probability=np.array([P[k] for k in keep], np.float16))
    write_csv(out / "face_found.csv", [{"picture": f, "clips_without_usable_face": int((c == 0).sum()), "mean_share_of_frames": float(c.mean()), "lowest_actor_share": float(min(c[g == x].mean() for x in actors))} for f, c in d["conf"].items()])
    drift(a, d, out)
    manifest(out, "score", {"chosen_C": {k: b["C"] for k, b in fits.items()}, "gates": {k: {f: {n: list(map(float, t)) for n, t in v.items()} for f, v in b["gates"].items()} for k, b in fits.items()}})
    for f in ("summary", "planned_comparisons", "summary_blur", "summary_dark", "bootstrap_differences", "face_found"):
        print((out / f"{f}.csv").read_text())


def drift(a, d, out):
    """How far noise moves the features, and what each noise recording is like."""
    from scipy.signal import welch

    from presenq_cpu.utils.files import write_csv
    rows = []
    for f in wv.FRONT:
        X = d["A"][f]["clean"]
        sd = np.maximum(X.std(0), 1e-12)
        mixed = np.maximum(np.vstack([d["A"][f][c] for c in COPIES]).std(0), 1e-12)
        for c in [*NOISE, *SEGMENTS, STATIONARY]:
            z = d["A"][f][c] - X
            rows.append({"front_end": f, "sound": c, "median_shift_clean_units": float(np.median(np.sqrt(((z / sd) ** 2).mean(1)))), "median_shift_noisy_training_units": float(np.median(np.sqrt(((z / mixed) ** 2).mean(1)))), "share_of_shift_common_to_all_clips": float(((z / sd).mean(0) ** 2).sum() / ((z / sd) ** 2).mean(0).sum())})
    write_csv(out / "feature_drift.csv", rows)
    if not a.demand:
        return
    for c in wv.configs():
        na.NOISE.update(na.load_noise(a.demand, c))
    res = []
    for p, y in na.NOISE.items():
        y = y.astype(float) - y.mean()
        fr, sp = welch(y, 16000, nperseg=1024)
        e = np.sqrt((y[: len(y) // 160 * 160].reshape(-1, 160) ** 2).mean(1))
        db = 20 * np.log10(e + 1e-10)
        fe, se = welch(e / e.mean(), 100, nperseg=1024)
        res.append({"recording": p, "used_for": "training" if p in ("DKITCHEN", "OHALLWAY") else "test", "seconds": len(y) / 16000, "power_300_3400_hz": float(sp[(fr >= 300) & (fr <= 3400)].sum() / sp.sum()), "power_below_300_hz": float(sp[fr < 300].sum() / sp.sum()),
                    "spectral_centroid_hz": float((fr * sp).sum() / sp.sum()), "level_p95_minus_p5_db": float(np.percentile(db, 95) - np.percentile(db, 5)), "modulation_2_8_hz_share": float(se[(fe >= 2) & (fe <= 8)].sum() / se[(fe >= 0.25) & (fe <= 40)].sum())})
    write_csv(out / "noise_recordings.csv", res)


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.experiments.specs")
    ap.add_argument("cmd", choices=("bench", "memory", "worker", "audio", "fetch", "video", "fit", "score"))
    for x in ("cache", "work", "model", "landmarker", "out", "sound", "demand", "videos", "classifier", "reference", "front"):
        ap.add_argument("--" + x)
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)


if __name__ == "__main__":
    main()
