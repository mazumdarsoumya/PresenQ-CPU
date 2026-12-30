"""CPU cost of the pilot. Each thread count runs in a fresh process so library thread pools obey it.

python -m presenq_cpu.benchmarking.pilot_benchmark --audio AUDIO.zip --cache rows.pkl --out DIR [--video ACTOR.zip --landmarker MODEL.task]
"""
import argparse
import io
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")


def stats(ms):
    import numpy as np
    ms = np.asarray(ms)
    q = np.percentile(ms, [50, 90, 95, 99])
    return {"n": len(ms), "mean_ms": ms.mean(), "sd_ms": ms.std(ddof=1), "p50_ms": q[0], "p90_ms": q[1], "p95_ms": q[2], "p99_ms": q[3]}


def audio_worker(a):
    t0 = time.perf_counter()
    import librosa
    import numpy as np
    import psutil

    from presenq_cpu.audio.handcrafted import audio_features
    model, names = pickle.loads(Path(a.model).read_bytes())
    proc = psutil.Process()
    load, feat, pred, dur, first = [], [], [], [], None
    with zipfile.ZipFile(a.audio) as z:
        clips = [(m, z.read(m)) for m in a.clips.split(",")]
    ready = time.perf_counter()
    cpu0 = None
    for i, (_, raw) in enumerate(clips * 2):              # the first pass warms the JIT and caches
        if i == len(clips):
            cpu0, wall0 = sum(proc.cpu_times()[:2]), time.perf_counter()
        t = time.perf_counter()
        y, _ = librosa.load(io.BytesIO(raw), sr=16000, mono=True)
        t2 = time.perf_counter()
        f = audio_features(y)
        x = np.array([[f[n] for n in names]])
        t3 = time.perf_counter()
        model.predict_proba(x)
        t4 = time.perf_counter()
        first = first or (t4 - t) * 1000
        if i >= len(clips):
            load.append((t2 - t) * 1e3), feat.append((t3 - t2) * 1e3), pred.append((t4 - t3) * 1e3), dur.append(y.size / 16000)
    total = np.add(np.add(load, feat), pred)
    print(json.dumps({"stage": "audio end to end", "threads": a.threads, **stats(total), "decode_mean_ms": np.mean(load),
        "features_mean_ms": np.mean(feat), "model_mean_ms": np.mean(pred), "clip_mean_s": np.mean(dur), "real_time_factor": total.sum() / 1000 / sum(dur),
        "startup_ms": (ready - t0) * 1e3, "cold_first_clip_ms": first, "peak_rss_mb": proc.memory_info().rss / 2**20 if os.name == "nt" else __import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1024,
        "cpu_utilisation_cores": (sum(proc.cpu_times()[:2]) - cpu0) / (time.perf_counter() - wall0), "model_kb": Path(a.model).stat().st_size / 1024}, default=float))


def video_worker(a):
    import resource

    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision
    cv2.setNumThreads(a.threads)
    lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=a.landmarker, delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO, output_face_blendshapes=True, output_facial_transformation_matrixes=True))
    dec, inf, found, seconds, ts = [], [], 0, 0.0, 0
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(a.video) as z:
        for m in a.clips.split(","):
            cap = cv2.VideoCapture(z.extract(m, tmp))
            fps, n = cap.get(cv2.CAP_PROP_FPS), 0
            while True:
                t = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                n += 1
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(cv2.resize(frame, (a.width, round(h * a.width / w))), cv2.COLOR_BGR2RGB)
                t2 = time.perf_counter()
                ts += round(1000 / fps)
                r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts)
                t3 = time.perf_counter()
                dec.append((t2 - t) * 1e3), inf.append((t3 - t2) * 1e3)
                found += bool(r.face_landmarks)
            seconds += n / fps
    total = np.add(dec, inf)
    print(json.dumps({"stage": "video face landmarker per frame", "threads": f"opencv {a.threads}, mediapipe default", "width": a.width, "source": f"{w}x{h}@{fps:.2f}",
        **stats(total), "decode_mean_ms": np.mean(dec), "model_mean_ms": np.mean(inf), "real_time_factor": total.sum() / 1000 / seconds,
        "frames_per_second": 1000 / total.mean(), "face_found_rate": found / len(total),
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}, default=float))


def main():
    ap = argparse.ArgumentParser()
    for x in ("audio", "cache", "out", "video", "landmarker", "worker", "model", "clips"):
        ap.add_argument("--" + x)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--width", type=int, default=1280)
    a = ap.parse_args()
    if a.worker:
        return (audio_worker if a.worker == "audio" else video_worker)(a)
    import numpy as np

    from presenq_cpu import evaluation as ev
    from presenq_cpu.utils.files import cpu_model, write_csv
    cfg = json.loads(Path("configs/experiments/pilot.json").read_text())
    rows, _ = pickle.loads(Path(a.cache).read_bytes())
    X, names = ev.matrix(rows, "audio")
    y, g = np.array([r["emotion"] for r in rows]), np.array([r["actor"] for r in rows])
    dev = {f"{x:02d}" for x in set(g.tolist())}
    results = []

    def child(worker, archive, clips, threads, **kw):
        env = dict(os.environ, **{v: str(threads) for v in VARS})
        cmd = [sys.executable, "-m", "presenq_cpu.benchmarking.pilot_benchmark", "--worker", worker, "--threads", str(threads), "--clips", ",".join(clips), "--" + worker, archive]
        for k, v in kw.items():
            cmd += ["--" + k, str(v)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(r.stderr[-2000:])
        results.append(json.loads(r.stdout.strip().splitlines()[-1]))
        print(json.dumps(results[-1]))

    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(a.audio) as z:
        model = Path(tmp) / "audio_lr.pkl"
        model.write_bytes(pickle.dumps((ev.fit("lr", X, y, g, cfg).best_estimator_, names)))
        clips = sorted(m for m in z.namelist() if m.endswith(".wav") and Path(m).stem[-2:] in dev)[::11][:98]
        for t in cfg["threads"]:
            child("audio", a.audio, clips, t, model=model)
    if a.video:
        with zipfile.ZipFile(a.video) as z:
            clips = sorted(m for m in z.namelist() if Path(m).name.startswith("01-01") and Path(m).stem[-2:] in dev)[::10][:6]
        for w in (1280, 640, 320):
            child("video", a.video, clips, 4, landmarker=a.landmarker, width=w)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "cpu_benchmark_results.csv", [{"cpu": cpu_model(), "logical_cores": os.cpu_count(), **r} for r in results])


if __name__ == "__main__":
    main()
