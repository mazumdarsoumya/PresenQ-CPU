"""Errors by emotion from the saved development predictions. Descriptive, made after all results were known. No model is fitted.

python -m presenq_cpu.experiments.error_analysis results/development
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from presenq_cpu.utils.files import digest, write_csv

EMO = ("neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised")
SYSTEMS = ("visual", "ours_audio_clean", "ours_early_clean", "ours_early_noisy", "w2v2_early_clean", "w2v2_early_noisy")
SEED = 20261229


def confusion(rows, system):
    """Rows: portrayed emotion. Columns: predicted emotion."""
    cm = np.zeros((8, 8), int)
    for r in rows:
        cm[int(r["true"]) - 1, int(r[system]) - 1] += 1
    return cm


def f1(cm):
    """F1 per emotion, for one matrix or a stack of them."""
    d = cm.sum(-1) + cm.sum(-2)
    return np.divide(2 * np.diagonal(cm, axis1=-2, axis2=-1), d, out=np.zeros(d.shape), where=d > 0)


def main(root):
    src, out = Path(root) / "w2v2/main/predictions.csv", Path(root) / "error_analysis"
    out.mkdir(exist_ok=True)
    rows = list(csv.DictReader(open(src)))
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    noise = [c for c in conds if c != "clean"]
    actors = sorted({int(r["actor"]) for r in rows})
    cell = {}
    for r in rows:
        cell.setdefault((r["condition"], int(r["actor"])), []).append(r)
    cms = {s: np.array([[confusion(cell[c, a], s) for a in actors] for c in conds]) for s in SYSTEMS}       # condition, actor, 8, 8
    pick = np.random.default_rng(SEED).integers(0, len(actors), (2000, len(actors)))
    # as in the score tables: F1 per condition on pooled clips, then the mean over conditions
    score = lambda s, k, who: (f1(cms[s][0][who].sum(-3)) if k == "clean" else np.mean([f1(m[who].sum(-3)) for m in cms[s][1:]], 0))
    table, share, pairs = [], [], []
    for k in ("clean", "noise"):
        for s in SYSTEMS:
            v, b = score(s, k, np.arange(len(actors))), score(s, k, pick)
            tot = (cms[s][0] if k == "clean" else cms[s][1:].sum(0)).sum(0)
            for i, e in enumerate(EMO):
                table.append({"clips": k, "system": s, "emotion": e, "f1": v[i], "f1_low": np.percentile(b[:, i], 2.5), "f1_high": np.percentile(b[:, i], 97.5), "recall": tot[i, i] / tot[i].sum(), "precision": tot[i, i] / max(tot[:, i].sum(), 1)})
                share.append({"clips": k, "system": s, "emotion": e, "share_of_predictions": tot[:, i].sum() / tot.sum(), "share_of_clips": tot[i].sum() / tot.sum()})
            for i in range(8):
                for j in range(8):
                    if i != j:
                        pairs.append({"clips": k, "system": s, "portrayed": EMO[i], "predicted": EMO[j], "count": int(tot[i, j]), "share_of_portrayed": tot[i, j] / tot[i].sum(), "share_of_errors": tot[i, j] / (tot.sum() - np.trace(tot))})
    intensity = []
    for k, cs in (("clean", ["clean"]), ("noise", noise)):
        for s in SYSTEMS:
            for code, name in (("01", "normal"), ("02", "strong")):
                use = [r for r in rows if r["condition"] in cs and r["clip"].split("-")[3] == code and r["true"] != "1"]
                intensity.append({"clips": k, "system": s, "intensity": name, "predictions": len(use), "accuracy": float(np.mean([r["true"] == r[s] for r in use]))})
    write_csv(out / "f1_by_emotion.csv", table)
    write_csv(out / "prediction_share.csv", share)
    write_csv(out / "confusions.csv", pairs)
    write_csv(out / "accuracy_by_intensity.csv", intensity)
    git = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (out / "manifest.json").write_text(json.dumps({"source": str(src), "source_sha256": digest(src, "sha256"), "git_commit": git, "created_utc": time.strftime("%FT%TZ", time.gmtime()), "seed": SEED,
        "status": "descriptive, after all results were known; no tests", "sha256": {p.name: digest(p, "sha256") for p in sorted(out.glob("*.csv"))}}, indent=2) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
