"""Error analysis: counting code on synthetic labels, and saved tables against the published summary."""
import csv
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, recall_score

from presenq_cpu.experiments import error_analysis as ea

ROOT = Path(__file__).resolve().parents[2] / "results/development"


class ErrorAnalysis(unittest.TestCase):
    def test_counts_match_sklearn(self):
        g = np.random.default_rng(0)
        t, p = g.integers(1, 9, 300), g.integers(1, 8, 300)                # class 8 is never predicted
        cm = ea.confusion([{"true": str(a), "s": str(b)} for a, b in zip(t, p)], "s")
        np.testing.assert_array_equal(cm, confusion_matrix(t, p, labels=range(1, 9)))
        np.testing.assert_allclose(ea.f1(cm), f1_score(t, p, labels=range(1, 9), average=None, zero_division=0))
        np.testing.assert_allclose(ea.f1(np.stack([cm, cm]))[1], ea.f1(cm))

    def test_saved_tables(self):
        rows = list(csv.DictReader(open(ROOT / "error_analysis/f1_by_emotion.csv")))
        summary = {r["system"]: r for r in csv.DictReader(open(ROOT / "w2v2/main/summary.csv"))}
        for k in ("clean", "noise"):
            for s in ea.SYSTEMS:
                v = [float(r["f1"]) for r in rows if r["clips"] == k and r["system"] == s]
                self.assertEqual(len(v), 8)
                self.assertAlmostEqual(sum(v) / 8, float(summary[s][k]), delta=2e-6)
        pred = [r for r in csv.DictReader(open(ROOT / "w2v2/main/predictions.csv")) if r["condition"] != "clean"]
        t, p = ([int(r[c]) for r in pred] for c in ("true", "ours_early_clean"))
        want = recall_score(t, p, average=None)
        got = [float(r["recall"]) for r in rows if r["clips"] == "noise" and r["system"] == "ours_early_clean"]
        np.testing.assert_allclose(got, want, atol=1e-6)
        share = [float(r["share_of_predictions"]) for r in csv.DictReader(open(ROOT / "error_analysis/prediction_share.csv")) if r["clips"] == "noise" and r["system"] == "ours_early_clean"]
        np.testing.assert_allclose(share, np.bincount(p, minlength=9)[1:] / len(p), atol=1e-6)


if __name__ == "__main__":
    unittest.main()
