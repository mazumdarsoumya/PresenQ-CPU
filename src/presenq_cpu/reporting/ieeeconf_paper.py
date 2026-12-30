"""Figures, tables and number macros for the manuscript in the supplied ieeeconf class, from saved results only.

python -m presenq_cpu.reporting.ieeeconf_paper results OUT

Every value comes through presenq_cpu.specs_paper. This module changes labels, marks the best values and keeps the macros the text uses.
"""
import re
import shutil
import sys
import tempfile
from pathlib import Path

import matplotlib.text

from presenq_cpu.reporting import paper_tables
from presenq_cpu.reporting import specs_paper as sp
from presenq_cpu.utils.paths import ROOT

FIGURES = {"fig_architecture": "fig_architecture", "fig_conditions": "fig_noise_heatmap", "fig_cafes": "fig_cafes", "fig_tradeoff": "fig_tradeoff"}
WORDS = {
    "Noisy copies, training only": "Noise augmentation,\ntraining only", "wav2vec 2.0, frozen\n12 layers, whole clip": "wav2vec 2.0, frozen\n12 layers, complete audio",
    "one of the two audio front ends per system": "one of two audio branches per system", "152 values": "152 features", "1,024 values": "1,024 features", "342 values": "342 features",
    "Vision": "Visual only", "Vision alone": "Visual only", "Handcrafted, clean tr.": "Handcrafted, clean", "Handcrafted, noisy tr.": "Handcrafted, standard", "wav2vec 2.0, clean tr.": "wav2vec 2.0, clean",
    "wav2vec 2.0, noisy tr.": "wav2vec 2.0, standard", "wav2vec 2.0, + voices": "wav2vec 2.0, voices", "wav2vec 2.0, voices in training": "wav2vec 2.0, background voices",
    "wav2vec 2.0, first recipe": "wav2vec 2.0, standard", "Handcrafted, first recipe": "Handcrafted, standard", "Handcrafted audio": "Handcrafted, standard", "wav2vec 2.0 audio": "wav2vec 2.0, standard",
    "Mean in noise": "Mean noisy", "Median time per clip on one core (s)": "Median processing time per clip, one core (s)"}


def bold(rows, columns, low=()):
    """Bold the best printed value of every column, ties included. Rows are lists of cells."""
    for c in columns:
        v = {i: float(r[c].replace(",", "")) for i, r in enumerate(rows) if re.fullmatch(r"[\d.,]+", r[c])}
        best = (min if c in low else max)(v.values())
        for i in v:
            if v[i] == best:
                rows[i][c] = f"\\textbf{{{rows[i][c]}}}"


def rework(path, change, names, columns=(), low=()):
    """Read a generated table, let `change` edit header and rows, rename row labels, mark the best values."""
    lines = path.read_text().splitlines()
    first = next(i for i, l in enumerate(lines) if l == "\\midrule")
    head, body = lines[:first], lines[first:]
    rows = [(i, [c.strip() for c in l[:-3].split(" & ")]) for i, l in enumerate(body) if l.endswith("\\\\")]
    cells = [r for _, r in rows]
    for r in cells:
        for a, b in names:
            r[0] = r[0].replace(a, b)
    head = change(head, cells) or head
    bold(cells, columns, low)
    for i, r in rows:
        body[i] = " & ".join(r) + " \\\\"
    path.write_text("\n".join(head + body) + "\n")


def tables(out):
    sub = lambda *prs: lambda head, cells: [_all(l, prs) for l in head]

    def main(head, cells):
        cells[0][3:6] = [cells[0][8], cells[0][10], "--"]  # sound does not change the visual-only system
        for r in cells:
            r[:] = [c or "--" for c in r]
        return [_all(l, (("Clean training", "Clean training data"), ("Noisy training", "Noise-augmented training data"), ("Noise &", "Noisy &"), ("Noise &", "Noisy &"), ("$>$V", "$n_{>\\mathrm{V}}$"), ("$>$V", "$n_{>\\mathrm{V}}$"), ("int.", "CI"), ("int.", "CI"))) for l in head]
    rework(out / "main.tex", main, [("Vision", "Visual only"), ("audio", "audio only"), ("late, mean", "mean late fusion"), ("late, reliability", "reliability-weighted"), ("early, + steady noise", "early, stationary noise"), ("early, + voices", "early, background voices"), ("adaptive gate", "adaptive gating")], (2, 3, 4, 6, 8, 10))
    (out / "main.tex").rename(out / "main_results.tex")

    def tests(head, cells):
        for r in cells:
            n = r[3]
            r[3] = n.replace("\\rlap{*}", "") + ("/12" if "*" in n else "/18")
        return [_all(l, (("Sound", "Condition"), ("Actors", "Improved"))) for l in head]
    rework(out / "tests.tex", tests, [("H fusion, noisy vs. clean tr.", "H fusion, standard vs. clean"), ("vision", "visual"), ("steady", "stationary"), ("adaptive gate", "gating")])
    rework(out / "picture.tex", sub(("Noise", "Noisy"), ("Noise", "Noisy"), ("Noise", "Noisy")), [("Vision", "Visual only"), ("Handcr., audio", "H audio only"), ("Handcr., early", "H early fusion"), ("wav2vec, audio", "W audio only"), ("wav2vec, early", "W early fusion"), ("wav2vec, gate", "W adaptive gating")], range(1, 7))
    rework(out / "final_test.tex", sub(("Noise", "Noisy")), [("Audio, clean tr.", "Audio only, clean"), ("Vision", "Visual only"), ("Early, clean tr.", "Early fusion, clean"), ("Early, noisy tr.", "Early fusion, augmented")], range(1, 7))
    rework(out / "cost.tex", sub(("Mem.", "Memory"), ("p50", "$P_{50}$"), ("p95", "$P_{95}$"), ("p50", "$P_{50}$"), ("Noise", "Noisy")), [("Handcr.", "H"), ("wav2vec", "W")], range(2, 10), range(2, 8))


def _all(line, pairs):
    for a, b in pairs:
        line = line.replace(a, b, 1)
    return line


def macros(res, tmp, paper):
    """The macros used by the text. Values typed in the older paper are computed here."""
    sp.macros(res, tmp)
    m = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (tmp / "numbers.tex").read_text()))
    s = {r["system"]: r for r in sp.read(res / "specs/summary.csv")}
    cal = {(r["system"], r["sound"]): r for r in sp.read(res / "specs/calibration.csv")}
    gate = {r["a"]: float(r["mean_diff"]) for r in sp.read(res / "specs/planned_comparisons.csv")}
    drop = {r["condition"]: float(r["early_dropout"]) for r in sp.read(res / "noise_aware/macro_f1_by_condition.csv")}
    p50 = {(r["front_end"], r["cores"], r["stride"]): float(r["p50_ms"]) for r in sp.read(res / "specs/bench.csv")}
    for f, F in (("ours", "H"), ("w2v2", "W")):
        m[F + "CleanShift"] = f"${float(s[f + '_early_noisy']['clean']) - float(s[f + '_early_clean']['clean']):+.3f}$"
        m[f"Gate{F}Loss"] = f"{-gate[f + '_adaptive']:.3f}"
    for c, C in (("clean", "Clean"), ("noise", "Noise")):
        m["Conf" + C], m["Hit" + C] = f"{float(cal['w2v2_early_clean', c]['mean_confidence']):.2f}", f"{100 * float(cal['w2v2_early_clean', c]['accuracy']):.0f}"
    assert "interval" in m["SealVisNoise"]
    m["SealVisNoise"] = m["SealVisNoise"].replace("interval", "$t$ interval")  # six actors: t interval, not bootstrap
    m["DropClean"] = f"{drop['clean']:.3f}"
    m["ExtraSeconds"] = f"{(p50['w2v2', '1', '1'] - p50['ours', '1', '1']) / 1000:.1f}"
    used = set(re.findall(r"\\newcommand\{\\(\w+)\}", (ROOT / "results/paper_tables/numbers.tex").read_text()))      # the macros of the manuscript
    keep = [k for k in m if k in used]
    (paper / "numbers.tex").write_text("% Generated by presenq_cpu/ieeeconf_paper.py from results/. Do not edit by hand.\n" + "".join(f"\\newcommand{{\\{k}}}{{{m[k]}}}\n" for k in keep))
    return keep


def save(fig, out, name):
    if name in FIGURES:
        for t in fig.findobj(matplotlib.text.Text):
            t.set_text(WORDS.get(t.get_text(), t.get_text()))
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / f"{FIGURES[name]}.pdf", metadata={"CreationDate": None})
    sp.plt.close(fig)


def main(results, paper):
    res, paper = Path(results) / "development", Path(paper)
    sp.save = save
    for draw in (sp.architecture, lambda o: sp.tradeoff(res, o), lambda o: sp.cafes(res, o), lambda o: sp.heatmap(res, o)):
        draw(paper / "figures")
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t) / "paper"
        (tmp / "tables").mkdir(parents=True)
        paper_tables.main(res, Path(t) / "extended")
        sp.tables(res, tmp)
        sp.picture_table(res, tmp / "tables")
        sp.tests_table(res, tmp / "tables")
        tables(tmp / "tables")
        (paper / "tables").mkdir(parents=True, exist_ok=True)
        for f in ("main_results", "tests", "picture", "final_test", "cost"):
            shutil.copy(tmp / f"tables/{f}.tex", paper / f"tables/{f}.tex")
        print(len(macros(res, tmp, paper)), "macros")


if __name__ == "__main__":
    main(*sys.argv[1:3])
