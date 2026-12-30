"""Protocol amendment 4: audio noise and lower video frame rate, on the development actors only.

python -m presenq_cpu.experiments.run_robustness --audio AUDIO.zip --face FACE.zip --cache rows.pkl --out DIR --condition snr10|stride2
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


def _job(j):
    archive, member, kind, value, seed = j
    with zipfile.ZipFile(archive) as z:
        raw = z.read(member)
    if kind == "stride":
        lines = raw.decode().splitlines()
        return ft.face_features("\n".join(lines[:1] + lines[1::value]))
    import librosa
    y, _ = librosa.load(io.BytesIO(raw), sr=16000, mono=True)
    return ft.audio_features(add_noise(y, value, seed))


def main():
    ap = argparse.ArgumentParser()
    for x in ("audio", "face", "cache", "out", "condition"):
        ap.add_argument("--" + x, required=True)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    cfg = json.loads(Path("configs/experiments/pilot.json").read_text())
    rows, _ = pickle.loads(Path(a.cache).read_bytes())
    assert not ev.held_out_actors(cfg["seed"], cfg["test_actors_per_sex"]) & {r["actor"] for r in rows}
    kind = a.condition.rstrip("0123456789")
    value = int(a.condition[len(kind):])
    archive, modality = {"snr": (a.audio, "audio"), "stride": (a.face, "face")}[kind]
    with zipfile.ZipFile(archive) as z:
        member = {ft.parse_name(m)["clip"]: m for m in z.namelist() if m.endswith((".wav", ".csv"))}
    with ProcessPoolExecutor(a.workers) as ex:
        feats = list(ex.map(_job, [(archive, member[r["clip"]], kind, value, cfg["seed"] + i) for i, r in enumerate(rows)], chunksize=16))
    changed = [{**r, modality: f} for r, f in zip(rows, feats)]
    if kind == "stride":
        res = ev.run_cv(changed, cfg, cfg["seed"], ablations=False)
    else:
        res = ev.run_cv(rows, cfg, cfg["seed"], ablations=False, test_rows=changed)
    keep = ("audio_lr", "visual_lr", "early_lr", "late_mean", "late_reliability")
    res = {**res, "pred": {k: res["pred"][k] for k in keep}}
    table, per_actor = ev.score(res, cfg, cfg["seed"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    write_csv(Path(a.out) / f"robustness_{a.condition}.csv", [{"condition": a.condition, **r} for r in table])
    write_csv(Path(a.out) / f"robustness_{a.condition}_per_actor.csv",
              [{"actor": int(x), **{k: float(v[i]) for k, v in per_actor.items()}} for i, x in enumerate(np.unique(res["actor"]))])
    print(a.condition, {r["system"]: round(r["macro_f1"], 3) for r in table})


if __name__ == "__main__":
    main()
