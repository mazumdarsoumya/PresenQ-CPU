"""Amendment 10. Inputs are synthetic and test software only; no score here is evidence."""
import json
import unittest

import librosa  # noqa: F401
import numpy as np
import sklearn  # noqa: F401

from presenq_cpu.experiments import noise_aware as na
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.experiments import w2v2 as w


class W2V2(unittest.TestCase):
    def test_signals_cover_training_and_unseen_conditions(self):
        old, new = w.configs()
        na.NOISE.update({n: np.random.default_rng(i).standard_normal(64000).astype(np.float32) for i, n in enumerate(sorted({*old["train_noise"], *old["test_noise"], *new["test_noise"]} - {"white"}))})
        self.addCleanup(na.NOISE.clear)
        y = np.sin(np.arange(16000) / 20).astype(np.float32)
        s = w.signals("clip", y, old, new)
        self.assertLessEqual({"clean", "train0", "train1", "train2", *na.unseen(old), *na.unseen(new)}, set(s))
        self.assertEqual(len(na.unseen(old) + na.unseen(new)), 18)
        np.testing.assert_array_equal(s["clean"], y)
        again = w.signals("clip", y, old, new)
        self.assertTrue(all(np.array_equal(s[k], again[k]) for k in s))
        self.assertTrue(all(len(v) == len(y) for v in s.values()))

    def test_planned_comparisons_name_real_systems(self):
        for _, a, b in w.PLANNED + w.EXPLORATORY:
            self.assertIn(a, w.SYSTEMS)
            self.assertIn(b, w.SYSTEMS)

    def test_fold_uses_training_rows_only_and_combines_probabilities(self):
        g = np.random.default_rng(0)
        cfg = {**pl.config(), "C_grid_lr": [0.01]}
        actor, y = np.repeat(np.arange(10), 16), np.tile(np.arange(1, 9), 20)
        X = lambda: np.eye(8)[y - 1] + 0.3 * g.standard_normal((160, 8))
        conds = ["clean", "n"]
        d = {"y": y, "g": actor, "Xv": X(), "conf": np.ones(160), "conds": conds, "A": {f: {c: X() for c in ("clean", "train0", "train1", "train2", "n")} for f in w.FRONT}}
        te, tr = np.flatnonzero(actor >= 8), np.flatnonzero(actor < 8)
        _, out, ch = w.fold_job((0, tr, te, d, cfg))
        self.assertEqual(set(out["n"]), set(w.SYSTEMS))
        np.testing.assert_allclose(out["n"]["ours_mean_clean"], (out["n"]["ours_audio_clean"] + out["n"]["visual"]) / 2)
        d["y"] = y.copy()
        d["y"][te] = 1                                                    # labels of test rows must not matter
        _, other, _ = w.fold_job((0, tr, te, d, cfg))
        for s in w.SYSTEMS:
            np.testing.assert_array_equal(out["clean"][s], other["clean"][s])

    def test_configuration(self):
        c = json.loads(w.CONFIG.read_text())
        self.assertEqual(c["C_grid_wide"][: len(pl.config()["C_grid_lr"])], pl.config()["C_grid_lr"])


if __name__ == "__main__":
    unittest.main()
