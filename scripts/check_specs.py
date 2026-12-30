"""Recompute the results of docs/protocol/specs_protocol.md from saved predictions and raw timings with separate code: python scripts/check_specs.py"""
import csv
import itertools
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1] / "results/development"
S = R / "specs"


def read(p):
    return list(csv.DictReader(open(p)))


def f1(t, p):
    v = []
    for c in range(1, 9):
        d = np.sum(t == c) + np.sum(p == c)
        v.append(2 * np.sum((t == c) & (p == c)) / d if d else 0)
    return float(np.mean(v))


worst = 0.0


def same(a, b, what):
    global worst
    gap = abs(float(a) - float(b))
    worst = max(worst, gap)
    assert gap < 1e-6, (what, a, b)


z = np.load(S / "predictions.npz")
T, G = z["true"].astype(int), z["actor"].astype(int)
P = {tuple(k.split("|")): p.astype(int) for k, p in zip(z["keys"], z["predicted"])}
assert len(T) == 1080 and set(G.tolist()) == set(range(1, 25)) - {2, 7, 13, 14, 18, 21}
NOISE = [f"{p}_{s}" for p in ("OMEETING", "PCAFETER", "OOFFICE", "DLIVING", "PRESTO", "PSTATION") for s in (20, 10, 0)]
F = {k: f1(T, p) for k, p in P.items()}

for r in read(S / "macro_f1_by_condition.csv"):
    for s, v in r.items():
        if s not in ("picture", "sound") and v:
            same(F[r["picture"], r["sound"], s], v, (r["picture"], r["sound"], s))
for film, name in (("clean", "summary"), ("blur", "summary_blur"), ("dark", "summary_dark")):
    for r in read(S / f"{name}.csv"):
        n = [F[film, c, r["system"]] for c in NOISE]
        for a, b in ((F[film, "clean", r["system"]], "clean"), (np.mean(n), "noise_mean"), (np.median(n), "noise_median"), (min(n), "worst")):
            same(a, r[b], (film, r["system"], b))

# the systems shared with amendment 10, prediction by prediction
old = {}
for r in read(R / "w2v2/main/predictions.csv"):
    old.setdefault(r["condition"], {})[r["clip"]] = r
shared = [s for s in next(iter(old["clean"].values())) if s not in ("condition", "clip", "actor", "true")]
diff = sum(int(old[c][k][s]) != P["clean", c, s][i] for c in old for i, k in enumerate(z["clip"]) for s in shared)
print("labels that differ from amendment 10:", diff, "of", 1080 * len(old) * len(shared))
assert diff <= 5

signs = np.array(list(itertools.product((1, -1), repeat=18)))
ps = []
for r in read(S / "planned_comparisons.csv"):
    per = lambda s: np.array([np.mean([f1(T[G == x], P["clean", c, s][G == x]) for c in NOISE]) for x in np.unique(G)])
    d = per(r["a"]) - per(r["b"])
    p = float(np.mean(np.abs(signs @ d) >= abs(d.sum()) - 1e-12))
    same(d.mean(), r["mean_diff"], r["a"])
    same(p, r["p"], r["a"] + " p")
    assert (d > 0).sum() == int(r["actors_better"])
    ps.append((p, float(r["p_holm"])))
ps.sort()
same(ps[0][1], min(1, 2 * ps[0][0]), "Holm 1")
same(ps[1][1], max(ps[0][1], ps[1][0]), "Holm 2")

# calibration of the kept systems from the stored probabilities (half precision)
q = np.load(S / "probabilities.npz")
prob = {tuple(k.split("|")): v.astype(float) for k, v in zip(q["keys"], q["probability"])}
for r in read(S / "calibration.csv"):
    if ("clean", "clean", r["system"]) not in prob or r["sound"] == "noise_0db":
        continue
    cs = ["clean"] if r["sound"] == "clean" else NOISE
    p, t = np.vstack([prob["clean", c, r["system"]] for c in cs]), np.tile(T, len(cs))
    conf, hit = p.max(1), p.argmax(1) + 1 == t
    b = np.minimum(np.floor(conf * 10), 9)
    e = sum(abs(hit[b == i].sum() - conf[b == i].sum()) for i in range(10)) / len(t)
    brier = np.mean(((p - (t[:, None] == np.arange(1, 9))) ** 2).sum(1))
    assert abs(e - float(r["ece"])) < 2e-3 and abs(brier - float(r["brier"])) < 1e-3, r

# timings
raw = read(S / "bench_clips.csv")
assert len(raw) == 12 * 3 * 18
for r in read(S / "bench.csv"):
    use = [x for x in raw if all(x[k] == r[k] for k in ("front_end", "cores", "stride"))]
    ms, sec = np.array([float(x["total_ms"]) for x in use]), np.array([float(x["clip_s"]) for x in use])
    assert len(use) == 54
    for a, b in ((np.median(ms), "p50_ms"), (ms.mean(), "mean_ms"), (ms.sum() / 1000 / sec.sum(), "real_time_factor"), ((ms / 1000 / sec).max(), "worst_clip_rtf")):
        same(a, r[b], (r["front_end"], b))
# numbers typed by hand in paper/SPeCS2027/main.tex: value computed here, value printed there, digits
H, W, V = "ours_early_noisy", "w2v2_early_noisy", "visual"
m = lambda k, film="clean": np.mean([F[film, c, k] for c in NOISE])
share = lambda s, e: 100 * np.mean(P["clean", "PRESTO_0", s] == e)
cal = {(r["system"], r["sound"]): r for r in read(S / "calibration.csv")}
gate = {r["a"]: float(r["mean_diff"]) for r in read(S / "planned_comparisons.csv")}
drift = {r["sound"]: float(r["median_shift_clean_units"]) for r in read(S / "feature_drift.csv") if r["front_end"] == "w2v2"}
others = [drift[c] for c in NOISE if c.endswith("_0") and not c.startswith("PRESTO")]
c0, r0, st = F["clean", "clean", W], F["clean", "PRESTO_0", W], F["clean", "PRESTO_0_stationary", W]
below = sum(f1(T[G == x], P["clean", "PRESTO_0", W][G == x]) < f1(T[G == x], P["clean", "PRESTO_0", V][G == x]) for x in np.unique(G))
p50 = {(r["front_end"], r["cores"], r["stride"]): float(r["p50_ms"]) for r in read(S / "bench.csv")}
strides = [abs(q(f"{k}_stride{n}") - q(k)) for k in (H, W) for n in (2, 4) for q in (lambda s: F["clean", "clean", s], m)]
fourth = [abs(q(f"{k}_stride4") - q(k)) for k in (H, W) for q in (lambda s: F["clean", "clean", s], m)]
band = {r["recording"]: float(r["power_300_3400_hz"]) for r in read(S / "noise_recordings.csv") if r["used_for"] == "test"}
by_band = sorted(band, key=band.get)
assert by_band == sorted(band, key=lambda x: -F["clean", x + "_0", W]), "rank order by speech band"
assert max(strides) <= 0.012 and max(fourth) < 0.01 and below == 13
HAND = [(F["clean", "clean", H] - F["clean", "clean", "ours_early_clean"], -0.016, 3), (c0 - F["clean", "clean", "w2v2_early_clean"], 0.011, 3), (gate["ours_adaptive"], -0.043, 3), (gate["w2v2_adaptive"], -0.044, 3), (m(W + "_stride4"), 0.779, 3),
        (c0 - r0, 0.34, 2), (c0 - st, 0.24, 2), (st - r0, 0.10, 2), (share("w2v2_audio_noisy", 6), 48, 0), (share(W, 4), 33, 0), (share(W, 6), 26, 0), (drift["PRESTO_0"], 2.4, 1), (drift["PRESTO_0_stationary"], 2.4, 1), (min(others), 1.4, 1), (max(others), 1.9, 1),
        (float(cal["w2v2_early_clean", "clean"]["mean_confidence"]), 0.85, 2), (float(cal["w2v2_early_clean", "noise"]["mean_confidence"]), 0.82, 2), (100 * float(cal["w2v2_early_clean", "clean"]["accuracy"]), 84, 0), (100 * float(cal["w2v2_early_clean", "noise"]["accuracy"]), 62, 0),
        ((p50["w2v2", "1", "1"] - p50["ours", "1", "1"]) / 1000, 0.8, 1)]
for i, (a, b, n) in enumerate(HAND):
    assert abs(a - b) <= 0.5 * 10 ** -n + 1e-6, ("typed number", i, a, b)
print(len(HAND), "typed numbers of the paper agree")
print(f"largest difference {worst:.1e}, all checks passed")
