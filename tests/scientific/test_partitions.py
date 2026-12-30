"""No actor and no recording may be on both sides of a comparison."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from presenq_cpu import evaluation as ev
from presenq_cpu.augmentation.noise import rng_for
from presenq_cpu.experiments import babble, cafes, noise_aware, specs, w2v2
from presenq_cpu.experiments import pipeline as pl

ROOT = Path(__file__).resolve().parents[2]
SPLIT = json.loads((ROOT / "data/splits/actor_split.json").read_text())
HELD = {2, 7, 13, 14, 18, 21}


def test_split_file_equals_the_code():
    cfg = pl.config()
    assert set(SPLIT["held_out_actors"]) == HELD == pl.held_out(cfg)
    assert set(SPLIT["development_actors"]) == set(range(1, 25)) - HELD
    g = np.repeat(SPLIT["development_actors"], 60)
    folds = [sorted({int(x) for x in g[te]}) for _, te in ev.actor_folds(g, cfg["outer_folds"], cfg["seed"])]
    assert folds == [f["test_actors"] for f in SPLIT["outer_folds"]]
    assert sorted(a for f in folds for a in f) == SPLIT["development_actors"]


def test_outer_and_inner_folds_share_no_actor():
    from sklearn.model_selection import GroupKFold
    cfg, g = pl.config(), np.repeat(SPLIT["development_actors"], 4)
    for tr, te in ev.actor_folds(g, cfg["outer_folds"], cfg["seed"]):
        assert not set(g[tr]) & set(g[te])
        for a, b in GroupKFold(cfg["inner_folds"]).split(g[tr], g[tr], g[tr]):
            assert not set(g[tr][a]) & set(g[tr][b])


def test_scaler_and_penalty_are_fitted_on_training_rows_only():
    r = np.random.default_rng(0)
    X, y, g = r.standard_normal((160, 3)), np.tile(np.arange(1, 9), 20), np.repeat(np.arange(10), 16)
    m = ev.fit("lr", X, y, g, {"inner_folds": 2, "C_grid_lr": [0.1]}).best_estimator_
    np.testing.assert_allclose(m[0].mean_, X.mean(0))


def test_manifest_lists_only_development_clips():
    files = json.loads((ROOT / "data/manifests/ravdess_video_crc.json").read_text())["files"]
    assert len(files) == 1080
    assert {int(n[18:20]) for n in files} == set(SPLIT["development_actors"])
    assert all(n.startswith("01-01-") and len(v) == 2 for n, v in files.items())


@pytest.mark.parametrize("path", sorted(p.relative_to(ROOT).as_posix() for d in ("development", "acoustic_environments", "historical_holdout/rehearsal") for p in (ROOT / "results" / d).rglob("*") if p.suffix in (".csv", ".npz")))
def test_development_results_hold_no_held_out_actor(path):
    p = ROOT / path
    if p.suffix == ".npz":
        z = np.load(p)
        if "actor" not in z.files:                  # rows in the order of predictions.npz next to it
            assert z["probability"].shape[1] == 1080
            z = np.load(p.with_name("predictions.npz"))
        actors = set(np.unique(z["actor"]).tolist())
    else:
        actors = {int(r["actor"]) for r in csv.DictReader(open(p)) if r.get("actor", "").isdigit()}
    assert not actors & HELD


def test_held_out_file_holds_the_six_actors_only():
    actors = {int(r["actor"]) for r in csv.DictReader(open(ROOT / "results/historical_holdout/predictions.csv"))}
    assert actors == HELD


def test_training_and_test_sounds_are_separate():
    old, new = w2v2.configs()
    train, test = set(old["train_noise"]), {*old["test_noise"], *new["test_noise"]}
    assert not train & test
    assert not {*babble.EXTRA["babble"], *babble.EXTRA["steady"], *specs.COPIES} & set(babble.CONDS[1:])
    assert len(set(cafes.CAFES)) == 12
    assert noise_aware.rng_for is rng_for


def test_the_held_out_test_cannot_be_run_again():
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "presenq_cpu.experiments.sealed", "score"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode and "closed" in r.stderr
