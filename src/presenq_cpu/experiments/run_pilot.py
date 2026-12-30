"""Run protocol cpu-v1-pilot-1 on the development actors.

python -m presenq_cpu.experiments.run_pilot --audio AUDIO.zip --face FACE.zip --out results/development/pilot
The held-out actors are excluded before any clip is opened; this script has no option to score them.
"""
import argparse
import hashlib
import json
import pickle
import platform
import subprocess
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np

from presenq_cpu import evaluation as ev
from presenq_cpu.experiments import features as ft
from presenq_cpu.utils.files import cpu_model, md5, write_csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--face", required=True)
    ap.add_argument("--config", default="configs/experiments/pilot.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--platform", default="development container (not Kaggle)")
    ap.add_argument("--cache", default=None, help="feature cache kept outside the repository")
    a = ap.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    for key, path in (("audio", a.audio), ("face", a.face)):
        if md5(path) != cfg["sources"][key]["md5"]:
            raise SystemExit(f"{path}: MD5 differs from the published Zenodo value")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    seed, t0 = cfg["seed"], time.time()
    held = ev.held_out_actors(seed, cfg["test_actors_per_sex"])
    if a.cache and Path(a.cache).exists():
        rows, problems = pickle.loads(Path(a.cache).read_bytes())
    else:
        rows, problems = ft.build_table(a.audio, a.face, held, cfg["sample_rate"])
        if a.cache:
            Path(a.cache).write_bytes(pickle.dumps((rows, problems)))
    assert not held & {r["actor"] for r in rows}
    t1 = time.time()
    res = ev.run_cv(rows, cfg, seed)
    table, per_actor = ev.score(res, cfg, seed)
    pairs = [("early_lr", "audio_lr"), ("early_lr", "visual_lr"), ("late_mean", "early_lr"), ("late_reliability", "late_mean")]
    write_csv(out / "classification_metrics.csv", table)
    write_csv(out / "statistical_comparisons.csv", ev.compare(per_actor, pairs))
    actors = sorted({int(x) for x in res["actor"]})
    write_csv(out / "per_actor_macro_f1.csv", [{"actor": x, **{k: float(v[i]) for k, v in per_actor.items()}} for i, x in enumerate(actors)])
    write_csv(out / "raw_predictions.csv", [{"clip": r["clip"], "actor": r["actor"], "true": r["emotion"],
              **{k: int(v[i]) for k, v in res["pred"].items()}} for i, r in enumerate(rows)])
    np.savez_compressed(out / "probabilities.npz", y=res["y"], actor=res["actor"], **res["prob"])
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    manifest = {"protocol": cfg["protocol"], "platform": a.platform, "git_commit": git or None, "created_utc": time.strftime("%FT%TZ", time.gmtime()),
                "cpu": cpu_model(), "python": platform.python_version(),
                "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "librosa")},
                "config": cfg, "held_out_actors_not_scored": sorted(held), "development_actors": actors,
                "development_clips": len(rows), "incomplete_clips": problems, "n_audio_features": res["n_audio"],
                "n_visual_features": res["n_visual"], "chosen_hyperparameters": res["chosen"],
                "seconds": {"features_or_cache": round(t1 - t0, 1), "cross_validation": round(time.time() - t1, 1)},
                "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())
                           if p.name != "manifest.json" and p.is_file()}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")
    for r in sorted(table, key=lambda r: -r["macro_f1"]):
        print(f"{r['system']:32s} F1 {r['macro_f1']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}] acc {r['accuracy']:.3f}")


if __name__ == "__main__":
    main()
