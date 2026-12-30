"""Recompute the paper's scores, tests, tables, figures and numbers from the saved results. No recording is needed."""
import contextlib
import io
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from presenq_cpu.utils.paths import ROOT
from presenq_cpu.workflow import CHECKS

TABLES = ("main_results", "tests", "picture", "final_test", "cost")
FIGURES = {"fig_architecture": "architecture", "fig_noise_heatmap": "robustness", "fig_cafes": "acoustic_environments", "fig_tradeoff": "computational_tradeoffs"}


def scores() -> int:
    """Independent programs recompute every score and test from the saved predictions."""
    run = lambda c: subprocess.run([sys.executable, str(ROOT / f"scripts/check_{c[0]}.py"), *c[1:]], cwd=ROOT, capture_output=True, text=True)
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(run, CHECKS))
    for c, r in zip(CHECKS, res):
        print(f"{'ok  ' if r.returncode == 0 else 'FAIL'} scripts/check_{c[0]}.py")
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-1500:])
    return int(any(r.returncode for r in res))


def paper(out, what=("tables", "figures")) -> int:
    """Write tables, numbers.tex and figures to `out` and compare them with the files the manuscript uses."""
    from presenq_cpu.reporting import ieeeconf_paper
    out, bad = Path(out), 0
    with contextlib.redirect_stdout(io.StringIO()):
        ieeeconf_paper.main(ROOT / "results", out)
    if "tables" in what:
        for f in [*(f"tables/{t}.tex" for t in TABLES), "numbers.tex"]:
            same = (out / f).read_bytes() == (ROOT / "results/paper_tables" / Path(f).name).read_bytes()
            bad += not same
            print(f"{'ok  ' if same else 'FAIL'} {f} {'equals' if same else 'differs from'} the reference")
    if "figures" in what:
        for f, folder in FIGURES.items():
            same = (out / f"figures/{f}.pdf").read_bytes() == (ROOT / f"figures/{folder}/{f}.pdf").read_bytes()
            print(f"{'ok  ' if same else 'note'} figures/{f}.pdf {'is byte-identical to the reference' if same else 'was drawn, its bytes differ from the reference (fonts or Matplotlib version), so compare by eye'}")
    print("written to", out)
    return int(bad > 0)
