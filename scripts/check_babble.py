"""Recompute the scores and tests of protocol part G from the saved labels with separate code: python scripts/check_babble.py"""
import csv
import itertools
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results/development"
read = lambda p: list(csv.DictReader(open(p)))
a, b = np.load(R / "specs/predictions.npz"), np.load(R / "specs_babble/predictions.npz")
T, G = b["true"].astype(int), b["actor"]
assert (a["true"] == T).all() and (a["actor"] == G).all() and not {2, 7, 13, 14, 18, 21} & set(G.tolist()) and len(T) == 1080
P = {tuple(str(k).split("|")[1:]): p.astype(int) for k, p in zip(a["keys"], a["predicted"]) if str(k).startswith("clean|")} | {tuple(str(k).split("|")): p.astype(int) for k, p in zip(b["keys"], b["predicted"])}


def f1(t, p):
    return float(np.mean([2 * np.sum((t == c) & (p == c)) / max(np.sum(t == c) + np.sum(p == c), 1) for c in range(1, 9)]))


places = ("OMEETING", "PCAFETER", "OOFFICE", "DLIVING", "PRESTO", "PSTATION")
NOISE = [f"{p}_{s}" for p in places for s in (20, 10, 0)]
REST = ["PRESTO_0"] + [f"PRESTO_0_segment{i}" for i in range(1, 5)]
gap, n = 0.0, 0
for r in read(R / "specs_babble/macro_f1_by_condition.csv"):
    for s, v in r.items():
        if s != "sound":
            gap, n = max(gap, abs(f1(T, P[r["sound"], s]) - float(v))), n + 1
for r in read(R / "specs_babble/summary.csv"):
    x = [f1(T, P[c, r["system"]]) for c in NOISE]
    for v, k in ((np.mean(x), "noise_mean"), (min(x), "worst"), (np.mean(x[2::3]), "noise_0db_mean"), (np.mean([f1(T, P[c, r["system"]]) for c in REST]), "restaurant_0db_five_segments")):
        gap, n = max(gap, abs(v - float(r[k]))), n + 1
signs = np.array(list(itertools.product((1, -1), repeat=18)), np.int8)
rows, raw = read(R / "specs_babble/planned_comparisons.csv"), []
for r in rows:
    cs = REST if r["outcome"].startswith("rest") else NOISE
    d = np.array([np.mean([f1(T[G == x], P[c, r["a"]][G == x]) - f1(T[G == x], P[c, r["b"]][G == x]) for c in cs]) for x in np.unique(G)])
    p = float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12))
    raw.append(p)
    gap, n = max(gap, abs(d.mean() - float(r["mean_diff"])), abs(p - float(r["p"]))), n + 2
    assert int((d > 0).sum()) == int(r["actors_better"])
top = 0.0
for rank, i in enumerate(np.argsort(raw)):
    top = max(top, min(1, raw[i] * (len(raw) - rank)))
    gap, n = max(gap, abs(top - float(rows[i]["p_holm"]))), n + 1
print(n, "values, largest difference", f"{gap:.1e}")
assert gap < 1e-6
