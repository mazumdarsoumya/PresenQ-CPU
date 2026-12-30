"""Recompute the noise-aware results from the saved predictions with separate code, and the comparisons that were chosen after seeing the results.

python scripts/check_noise_aware.py results/development/noise_aware
"""
import csv
import io
import itertools
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
read = lambda n: list(csv.DictReader(open(out / n)))
rows = read("predictions.csv")
systems = [k for k in rows[0] if k not in ("condition", "clip", "actor", "true")]
unseen = [f"{n}_{s}" for n in ("OMEETING", "PCAFETER", "OOFFICE") for s in (20, 10, 0)]


def f1(t, p):
    total = 0
    for c in range(1, 9):
        tp, wrong = np.sum((t == c) & (p == c)), np.sum((t == c) != (p == c))
        total += 2 * tp / (2 * tp + wrong) if tp + wrong else 0
    return total / 8


by, actors = {}, sorted({int(r["actor"]) for r in rows})
for r in rows:
    by.setdefault(r["condition"], []).append(r)
S = {}
for c, rs in by.items():
    a, t = np.array([int(r["actor"]) for r in rs]), np.array([int(r["true"]) for r in rs])
    for s in systems:
        p = np.array([int(r[s]) for r in rs])
        S[c, s] = (f1(t, p), np.array([f1(t[a == x], p[a == x]) for x in actors]))
gaps = [abs(float(r[s]) - S[r["condition"], s][0]) for r in read("macro_f1_by_condition.csv") for s in systems]
SIGNS = np.array(list(itertools.product((1, -1), repeat=len(actors))), np.int8)


def test(a, b, conds):
    d = np.mean([S[c, a][1] - S[c, b][1] for c in conds], 0)
    return {"a": a, "b": b, "mean_diff": d.mean(), "actors_better": int((d > 0).sum()), "p": float(np.mean(np.abs(SIGNS @ d) >= abs(d.sum()) - 1e-12))}


for r in read("planned_comparisons.csv"):
    q = test(r["a"], r["b"], unseen)
    gaps += [abs(q["mean_diff"] - float(r["mean_diff"])), abs(q["p"] - float(r["p"]))]
# the result files are rounded to six decimals, so an exact match leaves gaps of at most 5e-7
print("clips per condition", {len(v) for v in by.values()}, "values", len(gaps), "largest gap", max(gaps), "beyond rounding", sum(g > 5.1e-7 for g in gaps))
extra = [{"clips": "unseen noise", **test(a, b, unseen)} for a, b in (("early_mixed", "visual"), ("early_dropout", "visual"), ("early_mixed", "early_dropout"), ("gate_mixed", "mean_mixed"))]
extra += [{"clips": "clean", **test(a, b, ["clean"])} for a, b in (("early_dropout", "early_clean"), ("early_mixed", "visual"))]
extra += [{"clips": "reverb", **test("early_mixed", "visual", ["reverb"])}]
buffer = io.StringIO(newline="")
w = csv.DictWriter(buffer, extra[0])
w.writeheader()
w.writerows(extra)
same = buffer.getvalue().encode() == (out / "exploratory_after_results.csv").read_bytes()
print("exploratory comparisons equal the stored file:", same)
sys.exit(int(max(gaps) > 5.1e-7 or not same))
