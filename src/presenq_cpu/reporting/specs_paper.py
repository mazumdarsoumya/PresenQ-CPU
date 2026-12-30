"""Figures, tables and number macros of the SPeCS 2027 paper, from saved results only.

python -m presenq_cpu.experiments.specs_paper results paper/SPeCS2027
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, GREY, BLUE, ORANGE = "#22272b", "#666666", "#257de0", "#f47230"
PLACE = {"OMEETING": "Meeting", "PCAFETER": "Cafeteria", "OOFFICE": "Office", "DLIVING": "Living room", "PRESTO": "Restaurant", "PSTATION": "Station"}
FRONT = {"ours": "Handcrafted", "w2v2": "wav2vec 2.0"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Nimbus Roman", "Liberation Serif", "DejaVu Serif"], "mathtext.fontset": "stix", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "svg.hashsalt": "presenq"})


def read(p):
    return list(csv.DictReader(open(p)))


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)


# ---------- figures ----------
def architecture(out):
    fig = plt.figure(figsize=(7.16, 2.0))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 179), ylim=(3.5, 53.5))
    ax.axis("off")

    def box(x, y, w, h, t, fill="white", ls="-", size=7.2):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc=fill, ec=INK, lw=0.8, ls=ls))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=size, linespacing=1.12)

    def arrow(*pts, ls="-"):
        xs, ys = zip(*pts)
        if len(pts) > 2:
            ax.plot(xs[:-1], ys[:-1], color=INK, lw=0.8, ls=ls, solid_joinstyle="miter")
        ax.annotate("", pts[-1], pts[-2], arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": INK, "ls": ls, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 7})
    box(1, 17, 15, 13, "MP4 clip")
    box(24, 28, 25, 11, "Audio track\n16 kHz, mono")
    box(24, 5, 25, 11, "Video frames\nall, 2nd or 4th")
    box(20.5, 44, 32, 8, "Noisy copies, training only", "#f1f2f3", (0, (3, 2)))
    box(63, 36.5, 39, 11, "Silence trimming, MFCC,\nspectrum, energy, pitch")
    box(63, 22.5, 39, 11, "wav2vec 2.0, frozen\n12 layers, whole clip")
    box(63, 5, 39, 11, "Face landmarker, frozen\nexpression, head pose")
    box(109, 36.5, 20, 11, "152 values")
    box(109, 22.5, 20, 11, "1,024 values")
    box(109, 5, 20, 11, "342 values")
    box(143, 16.5, 34, 20, "Early fusion:\nscaling and logistic\nregression on the joined\nvector, 8 classes", "#e9eef3")
    arrow((16, 25), (20, 25), (20, 33.5), (24, 33.5))
    arrow((16, 21), (20, 21), (20, 10.5), (24, 10.5))
    arrow((36.5, 44), (36.5, 39), ls=(0, (3, 2)))
    arrow((49, 33.5), (56, 33.5), (56, 42), (63, 42))
    arrow((56, 33.5), (56, 28), (63, 28))
    arrow((49, 10.5), (63, 10.5))
    for y in (42, 28, 10.5):
        arrow((102, y), (109, y))
    arrow((129, 42), (136, 42), (136, 32), (143, 32))
    ax.plot([129, 136, 136], [28, 28, 32], color=INK, lw=0.8)
    arrow((129, 10.5), (136, 10.5), (136, 21), (143, 21))
    ax.text(96, 50, "one of the two audio front ends per system", ha="center", va="center", fontsize=6.8, style="italic")
    ax.add_patch(plt.Rectangle((60, 20.5), 72, 32, fc="none", ec=GREY, lw=0.7, ls=(0, (1, 2))))
    save(fig, out, "fig_architecture")


def noise_curves(res, out):
    m = {r["sound"]: r for r in read(res / "specs/macro_f1_by_condition.csv") if r["picture"] == "clean"}
    x = range(4)
    level = lambda s: [float(m["clean"][s])] + [float(np.mean([float(m[f"{p}_{d}"][s]) for p in PLACE])) for d in (20, 10, 0)]
    fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.95), sharey=True)
    for ax, f in zip(axes, FRONT):
        ax.grid(axis="y", color="#e3e6e8", lw=0.5)
        ax.set_axisbelow(True)
        ax.plot(x, level("visual"), color=GREY, lw=1.2, ls=(0, (5, 3)), label="Vision alone")
        for k, c, mk, lab in (("noisy", BLUE, "o", "Fusion, noisy training"), ("clean", ORANGE, "s", "Fusion, clean training")):
            v = level(f"{f}_early_{k}")
            ax.plot(x, v, color=c, lw=1.6, marker=mk, ms=4.5, mec="white", mew=0.7, label=lab, clip_on=False)
            for i in ((0, 3) if (k == "noisy") == (f == "w2v2") else (3,)):
                up = k == "noisy" or i == 0
                ax.annotate(f"{v[i]:.2f}", (i, v[i]), xytext=(0, 4.5 if up else -4.5), textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=7)
        ax.set_title(FRONT[f] + " audio", fontsize=8)
        ax.set_xticks(x, ["Clean", "20 dB", "10 dB", "0 dB"], fontsize=7)
        ax.tick_params(axis="y", labelsize=7, length=0)
        ax.set(xlim=(-0.35, 3.35), ylim=(0.3, 0.95))
        ax.spines["left"].set_visible(False)
    axes[0].set_ylabel("Macro F1", fontsize=8)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h[1:] + h[:1], lab[1:] + lab[:1], loc="lower center", ncol=3, frameon=False, fontsize=6.6, bbox_to_anchor=(0.5, -0.015), columnspacing=0.9, handlelength=2.0, handletextpad=0.4)
    fig.subplots_adjust(left=0.115, right=0.985, top=0.9, bottom=0.235, wspace=0.1)
    save(fig, out, "fig_noise")


def voices(res) -> dict:
    """Scores, with intervals over actors, of early fusion trained with added voices or added steady noise (part G)."""
    from presenq_cpu import evaluation as ev
    from presenq_cpu.experiments import pipeline as pl
    cfg, z = pl.config(), np.load(res / "specs_babble/predictions.npz")
    y, g = z["true"].astype(int), z["actor"]
    actors, P = np.unique(g), {tuple(str(k).split("|")): p.astype(int) for k, p in zip(z["keys"], z["predicted"])}
    pick = np.random.default_rng(cfg["seed"]).integers(0, len(actors), (cfg["bootstrap"], len(actors)))
    noise = [f"{p}_{d}" for p in PLACE for d in (20, 10, 0)]

    def boot(c, s):
        cm = np.zeros((len(actors), 8, 8), int)
        np.add.at(cm, (np.searchsorted(actors, g), y - 1, P[c, s] - 1), 1)
        return ev._f1_from_cm(cm[pick].sum(1))
    out = {}
    for r in read(res / "specs_babble/summary.csv"):
        s = r["system"]
        if s.endswith(("_babble", "_steady")):
            for k, b in (("clean", boot("clean", s)), ("noise", np.mean([boot(c, s) for c in noise], 0))):
                r[k + "_low"], r[k + "_high"] = np.percentile(b, 2.5), np.percentile(b, 97.5)
            out[s] = r
    return out


def tradeoff(res, out):
    s = {r["system"]: r for r in read(res / "specs/summary.csv")}
    more = {int(r["system"][-1]) if "stride" in r["system"] else 1: r for r in read(res.parent / "acoustic_environments/specs_cafes/summary.csv") if r["picture"] == "clean"}
    t = {(r["front_end"], int(r["stride"])): float(r["p50_ms"]) / 1000 for r in read(res / "specs/bench.csv") if r["cores"] == "1"}
    fig, axes = plt.subplots(1, 3, figsize=(3.45, 1.85), sharey=True)
    for ax, k, title in zip(axes, ("clean", "noise_mean", "worst"), ("Clean", "Mean in noise", "Worst condition")):
        ax.grid(color="#e3e6e8", lw=0.5)
        ax.set_axisbelow(True)
        for f, c, mk in (("ours", BLUE, "o"), ("w2v2", ORANGE, "s")):
            q = [float(s[f"{f}_early_noisy" + ("" if n == 1 else f"_stride{n}")][k]) for n in (4, 2, 1)]
            x = [t[f, n] for n in (4, 2, 1)]
            ax.plot(x, q, color=c, lw=1.0, marker=mk, ms=4.5, mec="white", mew=0.6, label=FRONT[f] + " audio")
            for n, a, b in zip((4, 2, 1), x, q):
                low = f == "w2v2" or k == "worst"
                low = low if f == "w2v2" else k != "worst"
                ax.annotate(str(n), (a, b), xytext=(0, -4 if low else 4), textcoords="offset points", ha="center", va="top" if low else "bottom", fontsize=6.5)
        ax.plot([t["w2v2", n] for n in (4, 2, 1)], [float(more[n][k]) for n in (4, 2, 1)], "D--", color=ORANGE, lw=0.8, mfc="white", mec=ORANGE, mew=1.1, ms=3.8, label="wav2vec 2.0, voices in training", zorder=4)
        ax.set_title(title, fontsize=7.5)
        ax.set(xlim=(0.4, 2.8), ylim=(0.45, 0.92), xticks=[1, 2])
        ax.tick_params(labelsize=7, length=2)
    axes[0].set_ylabel("Macro F1", fontsize=8)
    axes[1].set_xlabel("Median time per clip on one core (s)", fontsize=7.5, labelpad=2)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=6.8, bbox_to_anchor=(0.54, -0.03), labelspacing=0.2)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.91, bottom=0.36, wspace=0.1)
    save(fig, out, "fig_tradeoff")


def cafes(res, out):
    """Twelve new cafes: score against the share of noise power in the speech band."""
    r = read(res.parent / "acoustic_environments/specs_cafes/cafes.csv")
    x = [100 * float(q["power_300_3400_hz"]) for q in r]
    fig, ax = plt.subplots(figsize=(3.45, 1.65))
    ax.grid(color="#e3e6e8", lw=0.5)
    ax.set_axisbelow(True)
    get = lambda s: [float(q[s]) for q in r]
    for a, b, c in zip(x, get("w2v2_early_noisy"), get("w2v2_early_babble")):
        ax.plot([a, a], [b, c], color="#b9bec2", lw=0.8, zorder=1)
    ax.plot(x, get("w2v2_early_babble"), "D", mfc="white", mec=ORANGE, mew=1.1, ms=4.2, label="wav2vec 2.0, voices in training")
    ax.plot(x, get("w2v2_early_noisy"), "s", color=ORANGE, ms=4.2, mec="white", mew=0.5, label="wav2vec 2.0, first recipe")
    ax.plot(x, get("ours_early_noisy"), "o", color=BLUE, ms=4.2, mec="white", mew=0.5, label="Handcrafted, first recipe")
    ax.axhline(get("visual")[0], color=GREY, lw=1, ls=(0, (6, 3)), label="Vision alone")
    ax.set(xlim=(0, 68), ylim=(0.5, 0.85), yticks=[0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("Noise power between 300 and 3,400 Hz (%)", fontsize=7.5, labelpad=2)
    ax.set_ylabel("Macro F1", fontsize=8)
    ax.tick_params(labelsize=7, length=2)
    fig.legend(loc="lower center", ncol=2, frameon=False, fontsize=6.8, bbox_to_anchor=(0.54, -0.03), labelspacing=0.2, handlelength=1.8)
    fig.subplots_adjust(left=0.125, right=0.985, top=0.97, bottom=0.4)
    save(fig, out, "fig_cafes")


def heatmap(res, out, full=False):
    """Every noise condition. The full version, with more systems, is reproducibility material."""
    m = {r["sound"]: r for r in read(res / "specs/macro_f1_by_condition.csv") if r["picture"] == "clean"}
    show = {"visual": "Vision", "ours_early_clean": "Handcrafted, clean tr.", "ours_early_noisy": "Handcrafted, noisy tr.", "w2v2_early_clean": "wav2vec 2.0, clean tr.", "w2v2_early_noisy": "wav2vec 2.0, noisy tr.", "w2v2_early_babble": "wav2vec 2.0, + voices"}
    for r in read(res / "specs_babble/macro_f1_by_condition.csv"):
        if r["sound"] in m:
            m[r["sound"]] |= {k: v for k, v in r.items() if k.endswith(("_babble", "_steady"))}
    if full:
        show = {"visual": "Vision"} | {f"{f}_{k}": f"{FRONT[f]}, {t}" for f in FRONT for k, t in (("audio_clean", "audio, clean tr."), ("audio_noisy", "audio, noisy tr."), ("early_clean", "early, clean tr."), ("early_noisy", "early, noisy tr."),
                                        ("mean_noisy", "mean, noisy tr."), ("reliability_noisy", "reliability, noisy tr."), ("select", "higher confidence"), ("quality", "quality gate"), ("adaptive", "adaptive gate"), ("audio_babble", "audio, + voices"), ("early_babble", "early, + voices"), ("early_steady", "early, + steady noise"))}
    cols = ["clean"] + [f"{p}_{d}" for p in PLACE for d in (20, 10, 0)]
    z = np.array([[float(m[c][s]) for c in cols] for s in show])
    x = np.array([0] + [1.4 + 3.25 * k + i for k in range(6) for i in range(3)])
    fig = plt.figure(figsize=(7.16, 0.5 + 0.195 * len(show)))
    ax = fig.add_axes([0.165, 0.02, 0.83, 1 - 0.42 / fig.get_figheight()])
    cmap = plt.get_cmap("Blues")
    for (i, j), v in np.ndenumerate(z):
        ax.add_patch(plt.Rectangle((x[j], i), 0.96, 0.92, fc=cmap((v - 0.1) / 0.95), ec="none"))
        ax.text(x[j] + 0.48, i + 0.47, f"{v:.2f}".lstrip("0"), ha="center", va="center", fontsize=7.2, color="white" if v > 0.66 else INK, fontweight="bold" if v < z[0, j] - 1e-9 else "normal")
    ax.set(xlim=(0, x[-1] + 1), ylim=(len(show), 0))
    ax.axis("off")
    for i, t in enumerate(show.values()):
        ax.text(-0.25, i + 0.47, t, ha="right", va="center", fontsize=7.4)
    ax.text(0.48, -0.15, "Clean", ha="center", va="bottom", fontsize=7.2)
    for k, t in enumerate(PLACE.values()):
        ax.text(x[1 + 3 * k] + 1.48, -1.0, t, ha="center", va="bottom", fontsize=7.4)
        for i, d in enumerate((20, 10, 0)):
            ax.text(x[1 + 3 * k + i] + 0.48, -0.15, f"{d} dB", ha="center", va="bottom", fontsize=6.6)
    save(fig, out, "ext_heatmap" if full else "fig_conditions")


# ---------- tables ----------
def tex(p, spec, head, body, group=()):
    lines = []
    for i, r in enumerate(body):
        lines += (["\\midrule"] if i in group else []) + [" & ".join(r) + " \\\\"]
    p.write_text("\\begin{tabular}{" + spec + "}\n\\toprule\n" + "\n".join(head) + "\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def tables(res, paper):
    out = paper / "tables"
    out.mkdir(exist_ok=True, parents=True)
    s = {r["system"]: r for r in read(res / "specs/summary.csv")}
    f = lambda r, k: f"{float(r[k]):.3f}"
    ci = lambda r, k: f"{float(r[k + '_low']):.2f}--{float(r[k + '_high']):.2f}"
    v, more = s["visual"], voices(res)
    rows = [["Vision", "342", f(v, "clean"), "", "", "", f(v, "clean"), ci(v, "clean"), f(v, "noise_mean"), ci(v, "noise"), f(v, "worst"), "--"]]
    kinds = (("audio", "audio"), ("early", "early fusion"), ("mean", "late, mean"), ("reliability", "late, reliability"))
    for fr, d in (("ours", 152), ("w2v2", 1024)):
        for k, t in kinds:
            a, b = s[f"{fr}_{k}_clean"], s[f"{fr}_{k}_noisy"]
            rows.append([f"{FRONT[fr]}, {t}", f"{d + (0 if k == 'audio' else 342):,}", f(a, "clean"), f(a, "noise_mean"), f(a, "worst"), a["conditions_above_vision"], f(b, "clean"), ci(b, "clean"), f(b, "noise_mean"), ci(b, "noise"), f(b, "worst"), b["conditions_above_vision"]])
        for b, t in ((s[f"{fr}_adaptive"], "adaptive gate"), (more[f"{fr}_early_steady"], "early, + steady noise"), (more[f"{fr}_early_babble"], "early, + voices")):
            rows.append([f"{FRONT[fr]}, {t}", f"{d + 342:,}", "", "", "", "", f(b, "clean"), ci(b, "clean"), f(b, "noise_mean"), ci(b, "noise"), f(b, "worst"), b["conditions_above_vision"]])
    tex(out / "main.tex", "lrcccccccccc", ["& & \\multicolumn{4}{c}{Clean training} & \\multicolumn{6}{c}{Noisy training} \\\\", "\\cmidrule(lr){3-6}\\cmidrule(lr){7-12}",
        "System & Dim. & Clean & Noise & Worst & $>$V & Clean & 95\\% int. & Noise & 95\\% int. & Worst & $>$V \\\\"], rows, (1, 8))
    b = {(r["front_end"], int(r["cores"]), int(r["stride"])): r for r in read(res / "specs/bench.csv")}
    mem = {(r["front_end"], int(r["cores"]), int(r["stride"])): float(r["peak_rss_mb"]) for r in read(res / "specs/bench_memory.csv")}
    rows = []
    for fr in FRONT:
        for n in (1, 2, 4):
            one, four, q = b[fr, 1, n], b[fr, 4, n], s[f"{fr}_early_noisy" + ("" if n == 1 else f"_stride{n}")]
            rows.append([{"ours": "Handcr.", "w2v2": "wav2vec"}[fr] if n == 1 else "", str(n), f"{float(one['p50_ms']):,.0f}", f"{float(one['p95_ms']):,.0f}", f"{float(one['real_time_factor']):.2f}", f"{float(four['p50_ms']):,.0f}", f"{float(four['real_time_factor']):.2f}", f"{mem[fr, 1, n]:,.0f}", f(q, "clean"), f(q, "noise_mean")])
    tex(out / "cost.tex", "@{}lcrrcrcrcc@{}", ["& & \\multicolumn{3}{c}{1 core} & \\multicolumn{2}{c}{4 cores} & Mem. & \\multicolumn{2}{c}{Macro F1} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(lr){6-7}\\cmidrule(l){9-10}",
        "Audio & $k$ & p50 & p95 & RTF & p50 & RTF & MB & Clean & Noise \\\\"], rows, (3,))
    z = read(res.parent / "historical_holdout/scores.csv")
    g = lambda sy, c: np.mean([float(r["macro_f1"]) for r in z if r["system"] == sy and (r["condition"] == c if c == "clean" else r["condition"] != "clean" and (c == "all" or r["condition"].endswith(f"_{c}")))])
    w = lambda sy: min(float(r["macro_f1"]) for r in z if r["system"] == sy and r["condition"] != "clean")
    rows = [[t] + [f"{g(k, c):.3f}" for c in ("clean", 20, 10, 0, "all")] + [f"{w(k):.3f}"] for k, t in (("audio", "Audio, clean tr."), ("visual", "Vision"), ("early_clean", "Early, clean tr."), ("early_noisy", "Early, noisy tr."))]
    tex(out / "final_test.tex", "lcccccc", ["System & Clean & 20\\,dB & 10\\,dB & 0\\,dB & Noise & Worst \\\\"], rows)


def picture_table(res, out):
    t = {f: {r["system"]: r for r in read(res / f"specs/summary{x}.csv")} for f, x in (("clean", ""), ("dark", "_dark"), ("blur", "_blur"))}
    rows = [[n] + [f"{float(t[f][k][c]):.3f}" for f in t for c in ("clean", "noise_mean")] for k, n in (("visual", "Vision"), ("ours_audio_noisy", "Handcr., audio"), ("ours_early_noisy", "Handcr., early"), ("w2v2_audio_noisy", "wav2vec, audio"), ("w2v2_early_noisy", "wav2vec, early"), ("w2v2_adaptive", "wav2vec, gate"))]
    tex(out / "picture.tex", "@{}lcccccc@{}", ["& \\multicolumn{2}{c}{Original} & \\multicolumn{2}{c}{Dark} & \\multicolumn{2}{c}{Blurred} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}", "System & Clean & Noise & Clean & Noise & Clean & Noise \\\\"], rows, (1, 3))


def tests_table(res, out):
    """Planned comparisons on development actors, one block per family. Families shown in part name the rest in the caption."""
    pick = lambda f, a, b: next(r for r in read((res.parent / "acoustic_environments" if f.startswith("specs_cafes") else res) / f) if r["a"] == a and r["b"] == b)
    W, N = "w2v2/main/planned_comparisons.csv", "noise_aware/planned_comparisons.csv"
    rows = []
    for t, snd, r in (("H fusion vs. H audio", "clean", pick("pipeline/statistical_comparisons.csv", "early_lr", "audio_lr")), ("H fusion vs. vision", "clean", pick("pipeline/statistical_comparisons.csv", "early_lr", "visual_lr")),
                      ("H fusion, noisy vs. clean tr.", "set 1", pick(N, "early_mixed", "early_clean")),
                      ("W fusion vs. H fusion", "clean", pick(W, "clean: w2v2_early_clean", "clean: ours_early_clean")), ("W fusion vs. H fusion", "noise", pick(W, "noise: w2v2_early_noisy", "noise: ours_early_noisy")),
                      ("W fusion vs. vision", "clean", pick(W, "clean: w2v2_early_clean", "clean: visual")), ("W fusion vs. vision", "noise", pick(W, "noise: w2v2_early_noisy", "noise: visual")),
                      ("H adaptive gate vs. H fusion", "noise", pick("specs/planned_comparisons.csv", "ours_adaptive", "ours_early_noisy")), ("W adaptive gate vs. W fusion", "noise", pick("specs/planned_comparisons.csv", "w2v2_adaptive", "w2v2_early_noisy"))):
        q = float(r["p_holm"])
        rows.append([t, snd, f"${float(r['mean_diff']):+.3f}$", r["actors_better"], f"{q:.3f}" if q >= 0.001 else "$<$0.001"])
    for r, (t, snd) in zip(read(res / "specs_babble/planned_comparisons.csv"), (("W + voices vs. W fusion", "rest."), ("W + voices vs. W + steady", "rest."), ("W + voices vs. W fusion", "noise"))):
        q = float(r["p_holm"])
        rows.append([t, snd, f"${float(r['mean_diff']):+.3f}$", r["actors_better"], f"{q:.3f}" if q >= 0.001 else "$<$0.001"])
    for r, t in zip(read(res.parent / "acoustic_environments/specs_cafes/planned_comparisons.csv"), ("W + voices vs. W fusion", "W + voices vs. W + steady", "W + voices vs. vision", "W + voices vs. H fusion")):
        rows.append([t, "caf\\'es", f"${float(r['mean_diff']):+.3f}$", f"{r['cafes_better']}\\rlap{{*}}", f"{float(r['p_holm']):.3f}"])
    tex(out / "tests.tex", "@{}llccc@{}", ["Comparison & Sound & Difference & Actors & $p$ \\\\"], rows, (2, 3, 7, 9, 12))


def macros(res, paper):
    """Every number of the running text that comes from a result file."""
    s = {r["system"]: r for r in read(res / "specs/summary.csv")}
    m = {}
    num = lambda x, n=3: f"{float(x):.{n}f}"
    for fr, F in (("ours", "H"), ("w2v2", "W")):
        for k, K in (("audio_clean", "AudC"), ("audio_noisy", "AudN"), ("early_clean", "EarC"), ("early_noisy", "EarN"), ("mean_clean", "MeaC"), ("mean_noisy", "MeaN"), ("reliability_noisy", "RelN"), ("adaptive", "Ada"), ("select", "Sel"), ("quality", "Qua")):
            r = s[f"{fr}_{k}"]
            m |= {F + K + "Clean": num(r["clean"]), F + K + "Noise": num(r["noise_mean"]), F + K + "Worst": num(r["worst"]), F + K + "Above": r["conditions_above_vision"], F + K + "Acc": num(100 * float(r["clean_accuracy"]), 1)}
    m |= {"VisClean": num(s["visual"]["clean"])}
    for k, K in (("audio", "Aud"), ("early", "Ear")):
        for t, T in (("clean", "C"), ("noisy", "N")):
            r = s[f"ours_full_{k}_{t}"]
            m |= {f"F{K}{T}Clean": num(r["clean"]), f"F{K}{T}Noise": num(r["noise_mean"]), f"F{K}{T}Worst": num(r["worst"])}
    cond = {(r["picture"], r["sound"]): r for r in read(res / "specs/macro_f1_by_condition.csv")}
    r = cond["clean", "PRESTO_0"]
    seg = lambda sy: [float(cond["clean", c][sy]) for c in ("PRESTO_0", *(f"PRESTO_0_segment{i}" for i in range(1, 5)))]
    for sy, K in (("ours_early_noisy", "H"), ("w2v2_early_noisy", "W"), ("w2v2_audio_noisy", "WAud"), ("ours_audio_noisy", "HAud"), ("w2v2_adaptive", "WAda")):
        m |= {f"Rest{K}": num(r[sy]), f"Rest{K}Lo": num(min(seg(sy))), f"Rest{K}Hi": num(max(seg(sy))), f"Rest{K}Mean": num(np.mean(seg(sy))), f"Stat{K}": num(cond["clean", "PRESTO_0_stationary"][sy])}
    for film, X in (("blur", "Blur"), ("dark", "Dark")):
        for r in read(res / f"specs/summary_{film}.csv"):
            for sy, K in (("visual", "Vis"), ("ours_early_noisy", "H"), ("w2v2_early_noisy", "W"), ("ours_adaptive", "HAda"), ("w2v2_adaptive", "WAda"), ("ours_audio_noisy", "HAud"), ("w2v2_audio_noisy", "WAud"), ("w2v2_reliability_noisy", "WRel"), ("ours_reliability_noisy", "HRel")):
                if r["system"] == sy:
                    m |= {f"{X}{K}Clean": num(r["clean"]), f"{X}{K}Noise": num(r["noise_mean"])}
    for r in read(res / "specs/planned_comparisons.csv"):
        K = "W" if r["a"].startswith("w2v2") else "H"
        m |= {f"Gate{K}Diff": f"{float(r['mean_diff']):+.3f}".replace("-", "$-$"), f"Gate{K}P": num(r["p_holm"]), f"Gate{K}Wins": r["actors_better"]}
    cal = {(r["system"], r["sound"]): r for r in read(res / "specs/calibration.csv")}
    for sy, K in (("ours_early_clean", "HC"), ("ours_early_noisy", "HN"), ("w2v2_early_clean", "WC"), ("w2v2_early_noisy", "WN"), ("visual", "V")):
        for c, C in (("clean", "Clean"), ("noise", "Noise")):
            m |= {f"Ece{K}{C}": num(cal[sy, c]["ece"]), f"Nll{K}{C}": num(cal[sy, c]["nll"], 2)}
    b = {(r["front_end"], int(r["cores"]), int(r["stride"])): r for r in read(res / "specs/bench.csv")}
    for (fr, n, k), r in b.items():
        K = ("H" if fr == "ours" else "W") + {1: "One", 4: "Four"}[n] + {1: "All", 2: "Second", 4: "Fourth"}[k]
        m |= {f"Share{K}": f"{100 * float(r['video_ms']) / float(r['mean_ms']):.0f}"}
        m |= {f"T{K}": f"{float(r['p50_ms']):,.0f}", f"Aud{K}": f"{float(r['audio_features_ms']):,.0f}", f"Vid{K}": f"{float(r['video_ms']):,.0f}", f"Rtf{K}": num(r["real_time_factor"], 2), f"Top{K}": num(r["worst_clip_rtf"], 2), f"Cold{K}": num(float(r["cold_start_ms"]) / 1000, 1), f"Lo{K}": f"{float(r['p50_lowest_repeat']):,.0f}", f"Hi{K}": f"{float(r['p50_highest_repeat']):,.0f}"}
    size = json.loads((res / "specs/manifest_bench.json").read_text())["sizes"]
    m |= {"FaceMB": num(size["face_model_mb"], 1), "SpeechMB": num(size["speech_model_mb"], 0), "ClassHKB": num(size["ours_classifier_kb"], 0), "ClassWKB": num(size["w2v2_classifier_kb"], 0)}
    for r in read(res / "specs/bootstrap_differences.csv"):
        K = {"restaurant 0 dB, mean of five segments": "BootSeg", "worst of 18 conditions, chosen anew in every resample": "BootWorst"}.get(r["quantity"])
        if r["picture"] == "blur" and r["quantity"].startswith("mean") and r["b"] == "w2v2_audio_noisy":
            K = "BootBlur"
        if K:
            m |= {K: f"${float(r['difference']):+.3f}$", K + "CI": f"${float(r['low']):.3f}$ to ${float(r['high']):.3f}$"}
    for r in read(res / "specs/noise_recordings.csv"):
        m |= {"Band" + PLACE.get(r["recording"], r["recording"]).replace(" ", ""): f"{100 * float(r['power_300_3400_hz']):.0f}"}
    for p in PLACE:
        m |= {f"Zero{K}{PLACE[p].replace(' ', '')}": num(cond["clean", f"{p}_0"][sy]) for sy, K in (("w2v2_early_noisy", "W"), ("ours_early_noisy", "H"))}
    bab = {(r["sound"]): r for r in read(res / "specs_babble/macro_f1_by_condition.csv")}
    for r in read(res / "specs_babble/summary.csv"):
        for sy, K in (("w2v2_early_babble", "VoW"), ("w2v2_early_steady", "StW"), ("ours_early_babble", "VoH"), ("w2v2_audio_babble", "VoWAud")):
            if r["system"] == sy:
                m |= {K + "Clean": num(r["clean"]), K + "Noise": num(r["noise_mean"]), K + "Worst": num(r["worst"]), K + "Seg": num(r["restaurant_0db_five_segments"]), K + "Zero": num(r["noise_0db_mean"]), K + "Stat": num(r["restaurant_steady"])}
    m |= {"VoWMeeting": num(bab["OMEETING_0"]["w2v2_early_babble"]), "VoWCafeteria": num(bab["PCAFETER_0"]["w2v2_early_babble"])}
    for r, K in zip(read(res / "specs_babble/planned_comparisons.csv"), ("VoOne", "VoTwo", "VoThree")):
        m |= {K: f"{float(r['mean_diff']):.3f}", K + "Wins": r["actors_better"]}
    for r in read(res / "specs_babble/bootstrap_differences.csv"):
        K = {("restaurant 0 dB, five segments", "w2v2_early_babble", "visual"): "VoVis", ("restaurant 0 dB, five segments", "w2v2_early_babble", "ours_early_noisy"): "VoHand", ("mean over 18 conditions", "ours_early_babble", "ours_early_noisy"): "VoHMean"}.get((r["outcome"], r["a"], r["b"]))
        if K:
            m |= {K: f"${float(r['difference']):+.3f}$", K + "CI": f"${float(r['low']):.3f}$ to ${float(r['high']):.3f}$"}
    for r in read(res.parent / "acoustic_environments/specs_cafes/summary.csv"):
        if r["picture"] == "clean" and "stride4" in r["system"]:
            m |= {"VoFourClean": num(r["clean"]), "VoFourNoise": num(r["noise_mean"]), "VoFourWorst": num(r["worst"])}
        if r["picture"] == "blur":
            m |= {"VoBlur" + ("Aud" if "audio" in r["system"] else "Ear"): num(r["noise_mean"])}
    for r in read(res.parent / "acoustic_environments/specs_cafes/bootstrap.csv"):
        K = {("w2v2_early_babble", ""): "CafVo", ("w2v2_early_noisy", ""): "CafFirst", ("w2v2_early_steady", ""): "CafSt", ("ours_early_noisy", ""): "CafH", ("w2v2_early_babble", "w2v2_early_noisy"): "CafGain"}.get((r["a"], r["b"])) if r["quantity"].endswith("cafes") else {("w2v2_early_babble", "w2v2_audio_babble"): "BlurVo", ("w2v2_adaptive", "w2v2_early_noisy"): "BlurGate"}.get((r["a"], r["b"])) if r["quantity"].startswith("blur") else None
        if K:
            m |= {K: num(r["value"]) if not r["b"] else f"${float(r['value']):+.3f}$", K + "CI": f"${float(r['low']):.3f}$ to ${float(r['high']):.3f}$"}
    low = [float(r["w2v2_early_babble"]) for r in read(res.parent / "acoustic_environments/specs_cafes/cafes.csv")]
    m |= {"CafLeast": num(min(low)), "CafRho": f"${json.loads((res.parent / 'acoustic_environments/specs_cafes/manifest_cafes.json').read_text())['spearman_speech_band_vs_first_recipe']['rho']:.2f}$"}
    # numbers of older experiments, from the generator of the extended version
    import re
    old = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (paper.parent / "extended/tables/numbers.tex").read_text()))
    m |= {k: v for k, v in old.items() if k.startswith(("Seal", "Abl", "Pre", "Sim", "EarlyF", "NeuSad", "CalmShare", "FearShare", "AudioFearShare", "Vs", "RelP", "MeanP", "WideShift"))}
    lines = ["% generated by presenq_cpu/specs_paper.py"] + [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()]
    assert all(k.isalpha() for k in m)
    (paper / "numbers.tex").write_text("\n".join(lines) + "\n")


def main(results, paper):
    results, paper = Path(results), Path(paper)
    res = results / "development"
    architecture(paper / "figures")
    noise_curves(res, paper / "figures")
    tradeoff(res, paper / "figures")
    cafes(res, paper / "figures")
    heatmap(res, paper / "figures")
    heatmap(res, paper / "figures", full=True)
    tables(res, paper)
    picture_table(res, paper / "tables")
    tests_table(res, paper / "tables")
    macros(res, paper)


if __name__ == "__main__":
    main(*sys.argv[1:3])
