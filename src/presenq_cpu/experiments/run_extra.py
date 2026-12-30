"""Exploratory runs of protocol amendment 3 on the cached development features.

python -m presenq_cpu.experiments.run_extra --cache rows.pkl --out DIR --fold-seed 1
python -m presenq_cpu.experiments.run_extra --cache rows.pkl --out DIR --egemaps AUDIO.zip
"""
import argparse
import io
import json
import pickle
import zipfile
from pathlib import Path

from presenq_cpu import evaluation as ev
from presenq_cpu.features import parse_name
from presenq_cpu.utils.files import write_csv


def _egemaps(job):
    archive, member = job
    import opensmile
    import soundfile as sf
    global _SMILE
    if "_SMILE" not in globals():
        _SMILE = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02, feature_level=opensmile.FeatureLevel.Functionals)
    with zipfile.ZipFile(archive) as z:
        y, sr = sf.read(io.BytesIO(z.read(member)), dtype="float32", always_2d=True)
    f = _SMILE.process_signal(y.mean(1), sr).iloc[0]
    return {"spec_" + k: float(v) for k, v in f.items()}


def egemaps_rows(rows, archive, workers=4):
    from concurrent.futures import ProcessPoolExecutor
    with zipfile.ZipFile(archive) as z:
        member = {parse_name(m)["clip"]: m for m in z.namelist() if m.endswith(".wav")}
    with ProcessPoolExecutor(workers) as ex:
        feats = list(ex.map(_egemaps, [(archive, member[r["clip"]]) for r in rows], chunksize=16))
    return [{**r, "audio": f} for r, f in zip(rows, feats)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fold-seed", type=int)
    ap.add_argument("--egemaps")
    a = ap.parse_args()
    cfg = json.loads(Path("configs/experiments/pilot.json").read_text())
    rows, _ = pickle.loads(Path(a.cache).read_bytes())
    assert not ev.held_out_actors(cfg["seed"], cfg["test_actors_per_sex"]) & {r["actor"] for r in rows}
    seed = cfg["seed"] if a.fold_seed is None else a.fold_seed
    name = f"fold_seed_{seed}"
    if a.egemaps:
        n = len(rows)
        rows, name = egemaps_rows(rows, a.egemaps), "egemaps"
        assert len(rows) == n
    res = ev.run_cv(rows, cfg, seed, ablations=False)
    table, _ = ev.score(res, cfg, cfg["seed"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    write_csv(Path(a.out) / f"{name}.csv", [{"run": name, "fold_seed": seed, "n_audio_features": res["n_audio"], **r} for r in table])
    print(name, {r["system"]: round(r["macro_f1"], 3) for r in table})


if __name__ == "__main__":
    main()
