"""Command line of PresenQ-CPU. Each command starts the programs of the study and prints what it starts."""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

from presenq_cpu import __version__, workflow
from presenq_cpu.utils.paths import ROOT


def run(calls, a) -> int:
    cpu = json.loads((ROOT / "configs/cpu/default.json").read_text())
    env = os.environ | {v: str(a.threads or cpu["numeric_threads_per_process"]) for v in cpu["variables"]}
    for c in calls:
        print("+ python", shlex.join(c), flush=True)
        if a.dry_run:
            continue
        t = time.time()
        code = subprocess.run([sys.executable, *c], cwd=ROOT, env=env).returncode
        print(f"  {'done' if not code else f'failed with code {code}'} in {time.time() - t:.0f} s", flush=True)
        if code:
            return code
    return 0


def doctor(a):
    from presenq_cpu.doctor import run as check
    return check(a.data)


def prepare_data(a):
    from presenq_cpu.utils.download import SOURCES, prepare
    names = [*SOURCES, "cafes"]
    if not a.what:
        for n in SOURCES:
            print(f"{n:11s}{SOURCES[n]['what']}. Licence: {SOURCES[n]['licence']}")
        print("cafes      TUT Acoustic Scenes 2016, the 78 cafe recordings, read by byte range from Zenodo 45739. Licence: non-commercial research")
        print("Name one or more of them, or 'all'. Nothing is downloaded without a name.")
        return 0
    for n in names if "all" in a.what else a.what:
        if n == "cafes":
            p = workflow.places(a.data)
            if run([workflow.call("cafes", "fetch", p, "noise")], a):
                return 1
        elif a.dry_run:
            print(*(f"+ {e['url']} -> {Path(a.data) / e['path']}" for e in SOURCES[n]["files"]), sep="\n")
        else:
            prepare(n, Path(a.data))
    return 0


def extract_features(a):
    if not a.dry_run:
        missing = [c[c.index("--archive") + 1] for s in ("sound", "clean") if s in (a.steps or workflow.FEATURE_STEPS) for c in workflow.feature_calls(s, a.data)]
        missing = sorted({m for m in missing if not Path(m).exists()})
        if missing:
            raise SystemExit(f"{len(missing)} RAVDESS archives are missing, first {missing[0]}\nrun: presenq prepare-data ravdess --data {a.data}")
        for x in ("cache", "work"):
            workflow.places(a.data)[x].mkdir(parents=True, exist_ok=True)
    return next((c for s in a.steps or workflow.FEATURE_STEPS if (c := run(workflow.feature_calls(s, a.data), a))), 0)


def train(a):
    return run(workflow.train_calls(a.data), a)


def evaluate(a):
    out = Path(a.out).resolve()
    if out == (ROOT / "results").resolve():
        raise SystemExit("choose another folder than results/, the stored results are never overwritten")
    if not a.dry_run:                                      # the pipeline compares itself with the pilot
        shutil.copytree(ROOT / "results/development/pilot", out / "development/pilot", dirs_exist_ok=True)
    code = next((c for n in a.parts or workflow.EVALUATIONS if (c := run(workflow.evaluation_calls(n, a.data, out), a))), 0)
    if code or a.dry_run:
        return code
    from presenq_cpu.reporting.compare import report
    return report(out, ROOT / "results")


def benchmark(a):
    out = Path(a.out).resolve()
    if out == (ROOT / "results").resolve():
        raise SystemExit("choose another folder than results/, the stored results are never overwritten")
    return run(workflow.benchmark_calls(a.data, out), a)


def reproduce(a):
    from presenq_cpu.reporting import claims
    from presenq_cpu.reporting import reproduce as rep
    todo = {"scores": rep.scores, "tables": lambda: rep.paper(a.out, ("tables",)), "figures": lambda: rep.paper(a.out, ("figures",)), "claims": claims.report}
    if a.what == "paper":
        return rep.scores() | rep.paper(a.out) | claims.report()
    return todo[a.what]()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="presenq", description="PresenQ-CPU: audio-visual emotion recognition under noise, on a CPU.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add(name, f, text, data=True, out=None):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(f=f)
        if data:
            p.add_argument("--data", default="data/local", help="folder for downloads, features and models (default: data/local, ignored by git)")
            p.add_argument("--dry-run", action="store_true", help="print the programs without starting them")
            p.add_argument("--threads", type=int, help="threads per process for the numeric libraries (default: 1, several processes run at once)")
        if out:
            p.add_argument("--out", default=out, help=f"folder for new files (default: {out})")
        return p
    d = add("doctor", doctor, "check Python, packages, CPU-only setup and, with --data, the two models", data=False)
    d.add_argument("--data", default=None)
    add("prepare-data", prepare_data, "list or download the public inputs, with checksums").add_argument("what", nargs="*", choices=("landmarker", "wav2vec", "demand", "speech", "ravdess", "cafes", "all"), metavar="NAME")
    add("extract-features", extract_features, "features of all development clips and their noisy versions (hours)").add_argument("--steps", nargs="+", choices=workflow.FEATURE_STEPS)
    add("train", train, "fit the models of all six folds")
    add("evaluate", evaluate, "score the development experiments and compare them with results/", out="build/results").add_argument("--parts", nargs="+", choices=workflow.EVALUATIONS)
    add("benchmark", benchmark, "time and memory from MP4 file to probabilities (Linux)", out="build/results")
    add("reproduce", reproduce, "recompute scores, tables, figures and claims from saved results, no recordings needed", data=False, out="build/paper").add_argument("what", nargs="?", default="paper", choices=("paper", "scores", "tables", "figures", "claims"))
    a = ap.parse_args(argv)
    if getattr(a, "threads", None) is not None and a.threads < 1:
        ap.error("--threads must be at least 1")
    return a.f(a)


if __name__ == "__main__":
    sys.exit(main())
