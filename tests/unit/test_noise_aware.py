"""Noise-aware fusion. Inputs are synthetic and test software only."""
import json
import unittest

import librosa  # noqa: F401
import numpy as np
import sklearn  # noqa: F401

from presenq_cpu.experiments import noise_aware as na
from presenq_cpu.experiments import noise_combined as nc


class NoiseAware(unittest.TestCase):
    def setUp(self):
        self.cfg = json.loads(na.CONFIG.read_text())
        t = np.arange(48000) / 16000
        self.y = (0.2 * np.sin(2 * np.pi * 200 * t) * ((t % 1) < 0.6) + 1e-4 * np.random.default_rng(0).standard_normal(t.size)).astype(np.float32)

    def test_noise_level_and_repeatability(self):
        env = np.random.default_rng(1).standard_normal(200000).astype(np.float32) + 3
        for noise in (None, env):
            for db in (20, 0):
                z = na.mix(self.y, noise, db, na.rng_for("c", "t", 1))
                d = z.astype(float) - self.y
                self.assertAlmostEqual(10 * np.log10(np.mean(self.y.astype(float) ** 2) / np.mean(d ** 2)), db, delta=0.01)
                np.testing.assert_array_equal(z, na.mix(self.y, noise, db, na.rng_for("c", "t", 1)))
        self.assertFalse(np.array_equal(na.rng_for("c", "t", 1).random(3), na.rng_for("d", "t", 1).random(3)))

    def test_quality_falls_with_noise_and_ignores_volume(self):
        q = [na.quality(self.y)] + [na.quality(na.mix(self.y, None, s, na.rng_for("c", "t", 1))) for s in (20, 10, 0)]
        self.assertEqual(q, sorted(q, reverse=True))
        self.assertAlmostEqual(na.quality(self.y), na.quality(self.y * 0.5), delta=0.2)

    def test_gate_learns_to_trust_audio_only_when_quality_is_high(self):
        g = np.random.default_rng(2)
        y, q = g.integers(1, 9, 3000), g.uniform(5, 50, 3000)
        good = np.full((3000, 8), 0.02)
        good[np.arange(3000), y - 1] = 0.86
        bad = np.full((3000, 8), 0.125)
        middle = np.full((3000, 8), 0.07)
        middle[np.arange(3000), y - 1] = 0.51
        t = na.fit_gate(np.where(q[:, None] > 27, good, bad), middle, y, q)
        self.assertGreater(na.gate(t, 45), 0.9)
        self.assertLess(na.gate(t, 8), 0.1)

    def test_test_noise_never_occurs_in_training(self):
        c = self.cfg
        self.assertFalse(set(c["train_noise"]) & set(c["test_noise"]))
        self.assertFalse(set(c["train_snr_db"]) & set(c["test_snr_db"]))
        self.assertEqual(len(na.unseen(c)), 9)
        self.assertFalse(any(u.startswith("white") for u in na.unseen(c)))

    def test_combined_uses_new_places_only(self):
        c = json.loads(nc.CONFIG.read_text())
        self.assertFalse(set(c["test_noise"]) & set(self.cfg["train_noise"] + self.cfg["test_noise"]))
        self.assertFalse(set(c["test_snr_db"]) & set(self.cfg["train_snr_db"]))

    def test_dropout_rows(self):
        a, v = np.arange(6.0).reshape(3, 2), np.arange(9.0).reshape(3, 3) + 10
        x = nc.dropout_rows(a, v)
        self.assertEqual(x.shape, (9, 5))
        np.testing.assert_array_equal(x[:3], np.hstack([a, v]))
        np.testing.assert_array_equal(x[3:6], np.hstack([np.tile(a.mean(0), (3, 1)), v]))
        np.testing.assert_array_equal(x[6:], np.hstack([a, np.tile(v.mean(0), (3, 1))]))


if __name__ == "__main__":
    unittest.main()
