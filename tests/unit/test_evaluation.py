"""CPU V1.0 pilot code. Inputs are synthetic and test software only."""
import unittest

import librosa  # noqa: F401
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold

from presenq_cpu import evaluation as ev
from presenq_cpu.experiments import features as ft


class CpuV1(unittest.TestCase):
    def test_names_match_across_modalities_and_bad_codes_fail(self):
        a, v = ft.parse_name("x/03-01-05-01-02-01-07.wav"), ft.parse_name("01-01-05-01-02-01-07.csv")
        self.assertEqual((a["clip"], a["actor"], a["emotion"]), (v["clip"], 7, 5))
        for bad in ("03-01-05-01-02-01-25.wav", "03-01-09-01-02-01-07.wav", "03-01.wav"):
            with self.assertRaises(ValueError):
                ft.parse_name(bad)

    def test_pitch_of_a_known_tone(self):
        t = np.arange(16000) / 16000
        f = ft.audio_features(0.3 * np.sin(2 * np.pi * 220 * t))
        self.assertAlmostEqual(2 ** f["pros_logf0_mean"], 220, delta=4)
        with self.assertRaises(ValueError):
            ft.audio_features(np.zeros(100))

    def test_face_features_use_only_confident_frames(self):
        head = "frame, confidence, gaze_angle_x, gaze_angle_y, pose_Tx, pose_Ty, pose_Tz, pose_Rx, pose_Ry, pose_Rz, AU01_r, AU01_c"
        good, bad = "1,0.98,0,0,0,0,9,0,0,0,2,1", "1,0.1,0,0,0,0,9,0,0,0,99,0"
        f = ft.face_features("\n".join([head] + [good] * 4 + [bad]))
        self.assertEqual((f["au_AU01_mean"], f["au_AU01_rate"], f["valid_rate"]), (2.0, 1.0, 0.8))
        with self.assertRaises(ValueError):
            ft.face_features("\n".join([head] + [bad] * 5))

    def test_held_out_actors_balanced_and_repeatable(self):
        h = ev.held_out_actors(20261215, 3)
        self.assertEqual(h, ev.held_out_actors(20261215, 3))
        self.assertEqual((len(h), sum(a % 2 for a in h)), (6, 3))

    def test_sign_flip_and_holm(self):
        self.assertAlmostEqual(ev.sign_flip_p(np.ones(5)), 2 / 32)
        self.assertEqual(ev.sign_flip_p(np.array([1.0, -1.0])), 1.0)
        r = ev.compare({"a": np.arange(1., 7), "b": np.zeros(6), "c": np.arange(1., 7)[::-1]}, [("a", "b"), ("a", "c")])
        self.assertTrue(all(x["p_holm"] >= x["p"] for x in r))

    def test_fast_macro_f1_matches_sklearn_and_ece(self):
        rng = np.random.default_rng(0)
        y, p = rng.integers(1, 9, 300), rng.integers(1, 9, 300)
        cm = confusion_matrix(y, p, labels=ev.LABELS)
        self.assertAlmostEqual(float(ev._f1_from_cm(cm)), f1_score(y, p, average="macro"))
        self.assertAlmostEqual(ev.ece(y, np.eye(8)[y - 1]), 0.0)

    def test_actor_folds_equal_sklearn(self):
        g = np.repeat(np.arange(18), 5)
        want = GroupKFold(6, shuffle=True, random_state=20261215).split(g, g, g)
        for (a, b), (c, d) in zip(ev.actor_folds(g, 6, 20261215), want, strict=True):
            self.assertTrue((a == c).all() and (b == d).all())

    def test_noise_reaches_requested_snr(self):
        from presenq_cpu.augmentation.noise import add_noise
        y = np.sin(np.arange(16000) / 7).astype(np.float32)
        n = add_noise(y, 10, 0) - y
        self.assertAlmostEqual(10 * np.log10((y ** 2).mean() / (n ** 2).mean()), 10, places=2)

    def test_test_rows_change_scoring_only(self):
        rng = np.random.default_rng(2)
        rows = [{"actor": a, "emotion": e, "audio": {"mfcc_0": e + rng.normal() * .1, "pros_x": rng.normal()},
                 "face": {"au_0": rng.normal(), "conf": 0.9}} for a in range(9) for e in range(1, 9) for _ in range(2)]
        broken = [{**r, "audio": {"mfcc_0": 0.0, "pros_x": 0.0}} for r in rows]
        cfg = {"outer_folds": 3, "inner_folds": 2, "C_grid_lr": [10.0], "C_grid_svm": [1.0]}
        clean, bad = (ev.run_cv(rows, cfg, 1, False, t)["pred"] for t in (None, broken))
        y = np.array([r["emotion"] for r in rows])
        self.assertGreater((clean["audio_lr"] == y).mean(), 0.8)
        self.assertLess((bad["audio_lr"] == y).mean(), 0.2)
        self.assertTrue((clean["visual_lr"] == bad["visual_lr"]).all())

    def test_cv_has_no_signal_on_random_features(self):
        rng = np.random.default_rng(1)
        rows = [{"actor": a, "emotion": e, "audio": {f"mfcc_{i}": rng.normal() for i in range(3)} | {"pros_x": rng.normal()},
                 "face": {f"au_{i}": rng.normal() for i in range(3)} | {"conf": 0.9}}
                for a in range(12) for e in range(1, 9) for _ in range(3)]
        cfg = {"outer_folds": 3, "inner_folds": 2, "C_grid_lr": [0.01], "C_grid_svm": [1.0], "bootstrap": 50}
        table, _ = ev.score(ev.run_cv(rows, cfg, 1, ablations=False), cfg, 1)
        self.assertTrue(all(r["macro_f1"] < 0.25 for r in table))


if __name__ == "__main__":
    unittest.main()
