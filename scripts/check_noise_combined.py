"""Recompute the amendment 8 scores and tests from the saved predictions with separate code.

python scripts/check_noise_combined.py results/development/noise_combined
"""
import csv
import itertools
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
read = lambda n: list(csv.DictReader(open(out / n)))
SETS = {"clean": ["clean"], "missing_audio": ["missing_audio"], "missing_visual": ["missing_visual"],
        "new": [f"{n}_{s}" for n in ("DLIVING", "PRESTO", "PSTATION") for s in (20, 10, 0)], "old": [f"{n}_{s}" for n in ("OMEETING", "PCAFETER", "OOFFICE") for s in (20, 10, 0)]}


def f1(t, p):
    hit = [2 * np.sum((t == c) & (p == c)) / max(np.sum(t == c) + np.sum(p == c), 1) for c in range(1, 9)]
    return float(np.mean(hit))


by = {}
for r in read("predictions.csv"):
    by.setdefault(r["condition"], []).append(r)
systems = [k for k in by["clean"][0] if k not in ("condition", "clip", "actor", "true")]
actors, S = sorted({int(r["actor"]) for r in by["clean"]}), {}
for c, rs in by.items():
    a, t = (np.array([int(r[k]) for r in rs]) for k in ("actor", "true"))
    for s in systems:
        p = np.array([int(r[s]) for r in rs])
        S[c, s] = f1(t, p), np.array([f1(t[a == x], p[a == x]) for x in actors])
gaps = [abs(float(r[s]) - S[r["condition"], s][0]) for r in read("macro_f1_by_condition.csv") for s in systems]
gaps += [abs(float(r[k]) - np.mean([S[c, r["system"]][0] for c in v])) for r in read("summary.csv") for k, v in SETS.items()]
signs = np.array(list(itertools.product((1, -1), repeat=len(actors))), np.int8)
for r in read("planned_comparisons.csv") + read("exploratory_comparisons.csv"):
    (k, x), (_, z) = r["a"].split(": "), r["b"].split(": ")
    d = np.mean([S[c, x][1] - S[c, z][1] for c in SETS[k]], 0)
    gaps += [abs(d.mean() - float(r["mean_diff"])), abs(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12) - float(r["p"])), float(int((d > 0).sum()) != int(r["actors_better"]))]
print("clips per condition", {len(v) for v in by.values()}, "values", len(gaps), "largest gap", max(gaps), "(files hold six decimals)")
sys.exit(int(max(gaps) > 5.1e-7))
