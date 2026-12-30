"""Recompute the scores and tests of amendment 10 from predictions.csv with separate code: python scripts/check_w2v2.py"""
import csv
import itertools
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results/development"


def read(p):
    return list(csv.DictReader(open(R / p)))


def f1(t, p):
    v = []
    for c in range(1, 9):
        d = np.sum(t == c) + np.sum(p == c)
        v.append(2 * np.sum((t == c) & (p == c)) / d if d else 0)
    return float(np.mean(v))


rows, by = read("w2v2/main/predictions.csv"), defaultdict(list)
for r in rows:
    by[r["condition"]].append(r)
SYS = [k for k in rows[0] if k not in ("condition", "clip", "actor", "true")]
noise = [c for c in by if c != "clean"]
assert len(rows) == 20520 and len(noise) == 18 and not {r["actor"] for r in rows} & {"2", "7", "13", "14", "18", "21"}
T, G = ({c: np.array([int(r[k]) for r in v]) for c, v in by.items()} for k in ("true", "actor"))
P = {(c, s): np.array([int(r[s]) for r in v]) for c, v in by.items() for s in SYS}
worst = 0
for r in read("w2v2/main/summary.csv"):
    s = r["system"]
    worst = max(worst, abs(f1(T["clean"], P["clean", s]) - float(r["clean"])), abs(np.mean([f1(T[c], P[c, s]) for c in noise]) - float(r["noise"])))
signs = np.array(list(itertools.product((1, -1), repeat=18)))
for f in ("planned", "exploratory"):
    for r in read(f"w2v2/main/{f}_comparisons.csv"):
        (k, a), b = r["a"].split(": "), r["b"].split(": ")[1]
        per = lambda s: np.array([np.mean([f1(T[c][G[c] == x], P[c, s][G[c] == x]) for c in (["clean"] if k == "clean" else noise)]) for x in sorted(set(G["clean"]))])
        d = per(a) - per(b)
        p = np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12)
        worst = max(worst, abs(d.mean() - float(r["mean_diff"])), abs(p - float(r["p"])))
        assert (d > 0).sum() == int(r["actors_better"])
new, old = ({r["system"]: r for r in read(f)} for f in ("w2v2/main/summary.csv", "noise_combined/summary.csv"))
for s in ("early_clean", "early_noisy"):
    worst = max(worst, *(abs(float(new["ours_" + s][a]) - float(old[s][b])) for a, b in (("clean", "clean"), ("set1", "old"), ("set2", "new"))))
print(f"largest difference {worst:.1e}")
raise SystemExit(int(worst > 1e-5))
