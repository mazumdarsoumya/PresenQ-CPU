"""One program from an MP4 file to class probabilities, used for training, scoring and timing (protocol amendment 5).

python -m presenq_cpu.experiments.pipeline extract --archive Video_Speech_Actor_01.zip --landmarker M.task --cache DIR
python -m presenq_cpu.experiments.pipeline run     --cache DIR --out results/development/pipeline --condition clean|snr20|stride4
python -m presenq_cpu.experiments.pipeline bench   --cache DIR --landmarker M.task --out results/development/pipeline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

from presenq_cpu.audio.decoding import decode_audio
from presenq_cpu.utils.files import digest
from presenq_cpu.utils.paths import ROOT
from presenq_cpu.vision.functionals import GAZE, face_functionals  # noqa: F401, other programs read these names through this module
from presenq_cpu.vision.landmarks import track_face

CONFIG = ROOT / "configs/experiments/pipeline.json"


def config() -> dict:
    return json.loads(CONFIG.read_text())


def held_out(cfg) -> set:
    from presenq_cpu.evaluation.splits import held_out_actors
    return held_out_actors(cfg["seed"], cfg["test_actors_per_sex"])


def bench_member(members: list, actor: int) -> str:
    return members[(7 * actor) % len(members)]


def cmd_extract(a):
    from presenq_cpu.augmentation.noise import add_noise
    from presenq_cpu.experiments import features as ft
    cfg, cache = config(), Path(a.cache)
    if digest(a.landmarker, "sha256") != cfg["landmarker_sha256"]:
        raise SystemExit("the landmark model differs from the one in the configuration")
    (cache / "bench").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.archive) as z, tempfile.TemporaryDirectory() as tmp:
        members = sorted(m for m in z.namelist() if m.endswith(".mp4") and Path(m).name.startswith("01-01"))
        actors = {ft.parse_name(m)["actor"] for m in members}
        if len(actors) != 1 or actors & held_out(cfg):
            raise SystemExit("refused: one development actor per archive, and never a sealed actor")
        actor = actors.pop()
        if digest(a.archive, "md5") != cfg["sources"]["md5"][str(actor)]:
            raise SystemExit("MD5 differs from the published Zenodo value")
        order = sorted(cfg["snr_db"], reverse=True)
        rows = []
        for m in members:
            meta, path = ft.parse_name(m), z.extract(m, tmp)
            row = {k: meta[k] for k in ("clip", "actor", "emotion", "intensity", "statement", "repetition")}
            y = decode_audio(path, cfg["sample_rate"])
            row["audio"] = ft.audio_features(y)
            code = int(hashlib.sha256(row["clip"].encode()).hexdigest()[:8], 16)
            for db in order:
                row[f"audio_snr{db}"] = ft.audio_features(add_noise(y, db, cfg["seed"] + code))
            for s in cfg["strides"]:
                row["face" if s == 1 else f"face_stride{s}"] = face_functionals(*track_face(path, a.landmarker, s, cfg["input_width"]))
            if m == bench_member(members, actor):
                (cache / "bench" / Path(m).name).write_bytes(Path(path).read_bytes())
            os.unlink(path)
            rows.append(row)
    tmpf = cache / f"actor_{actor:02d}.part"
    tmpf.write_bytes(pickle.dumps(rows))
    tmpf.rename(cache / f"actor_{actor:02d}.pkl")
    print(f"actor {actor}: {len(rows)} clips")


def load_rows(cache, cfg) -> list:
    rows = [r for p in sorted(Path(cache).glob("actor_*.pkl")) for r in pickle.loads(p.read_bytes())]
    rows.sort(key=lambda r: r["clip"])                      # the pilot's order, so the folds and pooled scores match
    if {str(r["actor"]) for r in rows} != set(cfg["sources"]["md5"]) or len(rows) != 60 * len(cfg["sources"]["md5"]):
        raise SystemExit(f"incomplete cache: {len(rows)} clips")
    return rows


def cmd_run(a):
    import numpy as np

    from presenq_cpu import evaluation as ev
    from presenq_cpu.utils.files import write_csv
    cfg, out, c = config(), Path(a.out), a.condition
    out.mkdir(parents=True, exist_ok=True)
    rows, test, clean = load_rows(a.cache, cfg), None, c == "clean"
    if c.startswith("snr"):
        test = [{**r, "audio": r["audio_" + c]} for r in rows]
    elif not clean:
        rows = [{**r, "face": r["face_" + c]} for r in rows]
    res = ev.run_cv(rows, cfg, cfg["seed"], ablations=clean, test_rows=test)
    if not clean:
        res["pred"] = {k: res["pred"][k] for k in ("audio_lr", "visual_lr", "early_lr", "late_mean", "late_reliability")}
    table, per = ev.score(res, cfg, cfg["seed"])
    actors = np.unique(res["actor"])
    write_csv(out / f"metrics_{c}.csv", table)
    write_csv(out / f"per_actor_{c}.csv", [{"actor": int(x), **{k: float(v[i]) for k, v in per.items()}} for i, x in enumerate(actors)])
    if clean:
        write_csv(out / "statistical_comparisons.csv", ev.compare(per, [("early_lr", "audio_lr"), ("early_lr", "visual_lr"), ("late_mean", "early_lr"), ("late_reliability", "late_mean")]))
        import csv
        old = {int(r["actor"]): r for r in csv.DictReader(open(out.parent / "pilot/per_actor_macro_f1.csv"))}
        both = {**{"mediapipe_" + k: per[k] for k in ("visual_lr", "early_lr")},
                **{"openface_" + k: np.array([float(old[int(x)][k]) for x in actors]) for k in ("visual_lr", "early_lr")}}
        write_csv(out / "front_end_comparison.csv", ev.compare(both, [("mediapipe_" + k, "openface_" + k) for k in ("visual_lr", "early_lr")]))
        write_csv(out / "raw_predictions.csv", [{"clip": r["clip"], "actor": r["actor"], "true": r["emotion"], **{k: int(v[i]) for k, v in res["pred"].items()}} for i, r in enumerate(rows)])
        write_csv(out / "face_found.csv", [{"actor": int(x), **{k: float(np.mean([r[k]["conf"] for r in rows if r["actor"] == x])) for k in ("face", "face_stride4")}} for x in actors])
    from importlib.metadata import version
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / f"manifest_{c}.json").write_text(json.dumps({"protocol": cfg["protocol"], "condition": c, "git_commit": git, "platform": "development container (not Kaggle)",
        "created_utc": time.strftime("%FT%TZ", time.gmtime()), "clips": len(rows), "sealed_actors_not_downloaded": sorted(held_out(cfg)), "n_audio_features": res["n_audio"],
        "n_visual_features": res["n_visual"], "chosen_hyperparameters": res["chosen"], "packages": {p: version(p) for p in ("numpy", "scikit-learn", "librosa", "mediapipe", "opencv-python-headless", "av")}},
        indent=2, default=str) + "\n")
    for r in sorted(table, key=lambda r: -r["macro_f1"]):
        print(f"{c:8s} {r['system']:28s} F1 {r['macro_f1']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] acc {r['accuracy']:.3f}")


def worker(a):
    """Timed in a fresh process that may use `a.cores` cores."""
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[: a.cores])
    t0 = time.perf_counter()
    import resource

    import cv2
    import numpy as np

    from presenq_cpu.audio.handcrafted import audio_features
    model, na, nv = pickle.loads(Path(a.model).read_bytes())
    cv2.setNumThreads(a.cores)
    ref = pickle.loads(Path(a.reference).read_bytes())
    clips = sorted(Path(a.cache, "bench").glob("*.mp4"))
    assert len(clips) == len(ref)
    ready, rec, first, gap = time.perf_counter() - t0, [], None, 0.0
    for i, p in enumerate(clips[:2] + clips):
        t = [time.perf_counter()]
        y = decode_audio(str(p))
        t.append(time.perf_counter())
        fa = audio_features(y)
        t.append(time.perf_counter())
        track, names = track_face(str(p), a.landmarker, a.stride)
        t.append(time.perf_counter())
        fv = face_functionals(track, names)
        x = np.array([[fa[n] for n in na] + [fv[n] for n in nv]])
        model.predict_proba(x)
        t.append(time.perf_counter())
        first = first or t[-1] - t[0]
        if i >= 2:
            rec.append([*np.diff(t), t[-1] - t[0], y.size / 16000, len(track)])
            gap = max(gap, float(np.abs(x[0] - ref[p.name]).max()))
    r = np.array(rec)
    q = np.percentile(r[:, 4], [50, 95]) * 1000
    print(json.dumps({"cores": a.cores, "stride": a.stride, "clips": len(r), "clip_mean_s": r[:, 5].mean(), "p50_ms": q[0], "p95_ms": q[1], "mean_ms": r[:, 4].mean() * 1000,
        "real_time_factor": r[:, 4].sum() / r[:, 5].sum(), "worst_clip_rtf": (r[:, 4] / r[:, 5]).max(), "audio_decode_ms": r[:, 0].mean() * 1000, "audio_features_ms": r[:, 1].mean() * 1000,
        "video_decode_and_face_ms": r[:, 2].mean() * 1000, "face_features_and_model_ms": r[:, 3].mean() * 1000, "ms_per_video_frame": r[:, 2].sum() * 1000 / r[:, 6].sum(),
        "startup_ms": ready * 1000, "first_clip_ms": first * 1000, "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "largest_feature_difference_from_training": gap}, default=float))


def cmd_bench(a):
    import numpy as np

    from presenq_cpu import evaluation as ev
    from presenq_cpu.utils.files import cpu_model, write_csv
    cfg, results = config(), []
    rows = load_rows(a.cache, cfg)
    y, g = np.array([r["emotion"] for r in rows]), np.array([r["actor"] for r in rows])
    clips = {p.name for p in Path(a.cache, "bench").glob("*.mp4")}
    with tempfile.TemporaryDirectory() as tmp:
        for s in cfg["strides"]:
            use = rows if s == 1 else [{**r, "face": r[f"face_stride{s}"]} for r in rows]
            (Xa, na), (Xv, nv) = ev.matrix(use, "audio"), ev.matrix(use, "face")
            X = np.hstack([Xa, Xv])
            mp, rp = Path(tmp, f"m{s}.pkl"), Path(tmp, f"r{s}.pkl")
            mp.write_bytes(pickle.dumps((ev.fit("lr", X, y, g, cfg).best_estimator_, na, nv)))
            rp.write_bytes(pickle.dumps({f"01-{r['clip']}.mp4": x for r, x in zip(rows, X) if f"01-{r['clip']}.mp4" in clips}))
            for n in cfg["threads"]:
                env = dict(os.environ, **{v: str(n) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")})
                r = subprocess.run([sys.executable, "-m", "presenq_cpu.experiments.pipeline", "worker", "--cache", a.cache, "--landmarker", a.landmarker, "--model", str(mp),
                                    "--reference", str(rp), "--cores", str(n), "--stride", str(s)], env=env, capture_output=True, text=True)
                if r.returncode:
                    raise SystemExit(r.stderr[-2000:])
                results.append({"cpu": cpu_model(), **json.loads(r.stdout.strip().splitlines()[-1]), "classifier_kb": mp.stat().st_size / 1024, "face_model_mb": Path(a.landmarker).stat().st_size / 1e6})
                print(json.dumps(results[-1]), flush=True)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    write_csv(Path(a.out) / "end_to_end_benchmark.csv", results)


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.experiments.pipeline")
    ap.add_argument("cmd", choices=("extract", "run", "bench", "worker"))
    for x in ("archive", "landmarker", "cache", "out", "model", "reference"):
        ap.add_argument("--" + x)
    ap.add_argument("--condition", default="clean", choices=("clean", "snr20", "snr10", "snr0", "stride4"))
    ap.add_argument("--cores", type=int, default=1)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    {"extract": cmd_extract, "run": cmd_run, "bench": cmd_bench, "worker": worker}[a.cmd](a)


if __name__ == "__main__":
    main()
