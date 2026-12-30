"""Recompute the scores and tests of protocol part H from the saved labels with separate code: python scripts/check_cafes.py"""
import csv
import itertools
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results/development"
read = lambda p: list(csv.DictReader(open(p)))
z, g = np.load(R.parent / "acoustic_environments/specs_cafes/predictions.npz"), np.load(R / "specs_babble/predictions.npz")
T, G = z["true"].astype(int), z["actor"]
assert len(T) == 1080 and (T == g["true"]).all() and (G == g["actor"]).all() and not {2, 7, 13, 14, 18, 21} & set(G.tolist())
P = {tuple(str(k).split("|")): p.astype(int) for k, p in zip(z["keys"], z["predicted"])}


def f1(p):
    return float(np.mean([2 * np.sum((T == c) & (p == c)) / max(np.sum(T == c) + np.sum(p == c), 1) for c in range(1, 9)]))


NOISE = [f"{p}_{s}" for p in ("OMEETING", "PCAFETER", "OOFFICE", "DLIVING", "PRESTO", "PSTATION") for s in (20, 10, 0)]
gap, n = 0.0, 0
for r in read(R.parent / "acoustic_environments/specs_cafes/summary.csv"):
    x = [f1(P[r["picture"], c, r["system"]]) for c in NOISE]
    for v, k in ((f1(P[r["picture"], "clean", r["system"]]), "clean"), (np.mean(x), "noise_mean"), (min(x), "worst")):
        gap, n = max(gap, abs(v - float(r[k]))), n + 1
cafes = read(R.parent / "acoustic_environments/specs_cafes/cafes.csv")
assert len(cafes) == 12
for r in cafes:
    for s in list(r)[3:]:
        gap, n = max(gap, abs(f1(P["clean", r["cafe"], s]) - float(r[s]))), n + 1
rows, raw = read(R.parent / "acoustic_environments/specs_cafes/planned_comparisons.csv"), []
for r in rows:
    d = np.array([f1(P["clean", c["cafe"], r["a"]]) - f1(P["clean", c["cafe"], r["b"]]) for c in cafes])
    raw.append(np.mean([abs(np.dot(s, d)) >= abs(d.sum()) - 1e-12 for s in itertools.product((1, -1), repeat=12)]))
    gap, n = max(gap, abs(d.mean() - float(r["mean_diff"])), abs(raw[-1] - float(r["p"]))), n + 2
    assert int((d > 0).sum()) == int(r["cafes_better"])
top = 0.0
for rank, i in enumerate(np.argsort(raw, kind="stable")):
    top = max(top, min(1, raw[i] * (4 - rank)))
    gap, n = max(gap, abs(top - float(rows[i]["p_holm"]))), n + 1
print(n, "values, largest difference", f"{gap:.1e}")
assert gap < 1e-6
# statements of the paper that are typed by hand
s = {(r["picture"], r["system"]): r for r in read(R.parent / "acoustic_environments/specs_cafes/summary.csv")}
v = "w2v2_early_babble"
assert all(abs(float(s["clean", v][k]) - float(s["clean", v + "_stride4"][k])) < 0.01 for k in ("clean", "noise_mean", "worst"))
assert all(float(r[v]) > float(r["visual"]) and float(r[v]) > float(r["w2v2_early_noisy"]) for r in cafes) and sum(float(r[v]) > float(r["ours_early_noisy"]) for r in cafes) == 11
gate = {r["system"]: r for r in read(R / "specs/summary_blur.csv")}["w2v2_adaptive"]
assert f"{float(gate['noise_mean']):.3f}" == "0.650"
print("typed statements hold")
