"""Recompute the sealed-actor results from predictions.csv with separate code.

python scripts/check_historical_holdout.py results/historical_holdout
"""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
read = lambda n: list(csv.DictReader(open(out / n)))


def f1(t, p):
    return float(np.mean([2 * np.sum((t == c) & (p == c)) / max(np.sum(t == c) + np.sum(p == c), 1) for c in range(1, 9)]))


by = {}
for r in read("predictions.csv"):
    by.setdefault(r["condition"], []).append(r)
noise, systems = [c for c in by if c != "clean"], [k for k in by["clean"][0] if k not in ("condition", "clip", "actor", "true")]
actors, S, gaps = sorted({int(r["actor"]) for r in by["clean"]}), {}, []
for c, rs in by.items():
    a, t = (np.array([int(r[k]) for r in rs]) for k in ("actor", "true"))
    for s in systems:
        p = np.array([int(r[s]) for r in rs])
        S[c, s] = f1(t, p), float((t == p).mean()), np.array([f1(t[a == x], p[a == x]) for x in actors])
for r in read("scores.csv"):
    gaps += [abs(float(r["macro_f1"]) - S[r["condition"], r["system"]][0]), abs(float(r["accuracy"]) - S[r["condition"], r["system"]][1])]
per = lambda k, s: S["clean", s][2] if k == "clean" else np.mean([S[c, s][2] for c in noise], 0)
for i, r in enumerate(read("per_actor.csv")):
    gaps += [abs(float(r[f"{k}: {s}"]) - per(k, s)[i]) for k in ("clean", "noise") for s in systems]
for r in read("comparisons.csv"):
    d = per(r["clips"], r["a"]) - per(r["clips"], r["b"])
    half = 2.5705818366 * d.std(ddof=1) / np.sqrt(len(d))
    gaps += [abs(d.mean() - float(r["mean_difference"])), abs(d.mean() - half - float(r["t_low"])), abs(d.mean() + half - float(r["t_high"])), float((d > 0).sum() != int(r["actors_better"]))]
    if r["kind"] == "test":
        gaps.append(abs(np.mean([np.dot(s, d) >= d.sum() - 1e-12 for s in itertools.product((1, -1), repeat=len(d))]) - float(r["p_one_sided"])))
print("conditions", len(by), "clips", {len(v) for v in by.values()}, "actors", actors, "values", len(gaps), "largest gap", max(gaps))
print("system | clean F1 | clean accuracy | noise F1 | worst noise F1")
for s in systems:
    n = [S[c, s][0] for c in noise]
    print(f"{s} | {S['clean', s][0]:.3f} | {S['clean', s][1]:.3f} | {np.mean(n):.3f} | {min(n):.3f}")
sys.exit(int(max(gaps) > 5.1e-7))
