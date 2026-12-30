"""Checks of presenq_cpu/experiments/specs.py on made-up numbers. No recording and no score is involved."""
import json
import unittest
from pathlib import Path

import librosa  # noqa: F401
import numpy as np
import scipy  # noqa: F401
import sklearn  # noqa: F401

from presenq_cpu.experiments import features as ft
from presenq_cpu.experiments import specs

ROOT = Path(__file__).resolve().parents[2]


class Specs(unittest.TestCase):
    def test_adaptive_gate_prefers_the_reliable_modality(self):
        r = np.random.default_rng(0)
        y = r.integers(1, 9, 800)
        good, flat = np.full((800, 8), 0.03), r.dirichlet(np.ones(8), 800)
        good[np.arange(800), y - 1] = 0.79
        q = np.where(np.arange(800) < 400, 50.0, 10.0)           # audio is reliable only at high level contrast
        pa, pv = np.where((q > 20)[:, None], good, flat), np.where((q > 20)[:, None], flat, good)
        w = specs.adaptive(specs.fit_adaptive(pa, pv, y, q), pa, pv, q)
        self.assertGreater(w[:400].mean(), 0.9)
        self.assertLess(w[400:].mean(), 0.1)

    def test_stationary_noise_has_the_reference_spectrum(self):
        from scipy.signal import lfilter, welch
        r = np.random.default_rng(1)
        ref = lfilter([1], [1, -0.9], r.standard_normal(160000))
        n = specs.spectrum_noise(160000, ref, r)
        a, b = (welch(x, 16000, nperseg=512)[1] for x in (ref, n))
        k = np.log10(a / b)[3:-3]
        self.assertLess(np.std(k), 0.08)

    def test_untrimmed_keeps_silence_and_restores_the_function(self):
        y = np.zeros(32000, np.float32)
        y[12000:20000] = np.sin(np.arange(8000) * 0.1)
        self.assertAlmostEqual(specs.untrimmed(y)["pros_duration"], 2.0)
        self.assertLess(ft.audio_features(y)["pros_duration"], 1.0)

    def test_picture_degradation(self):
        img = np.zeros((64, 64, 3), np.uint8)
        img[:, 32:] = 200
        r = np.random.default_rng(0)
        self.assertLess(np.abs(np.diff(specs.degrade(img, "blur", r).astype(int), axis=1)).max(), 25)
        dark = specs.degrade(img, "dark", r)
        self.assertAlmostEqual(dark[:, 32:].mean(), 20, delta=1)
        self.assertEqual(dark.dtype, np.uint8)

    def test_no_test_actor_in_the_video_list(self):
        from presenq_cpu.experiments import pipeline as pl
        names = json.loads((ROOT / "data/manifests/ravdess_video_crc.json").read_text())["files"]
        self.assertEqual(len(names), 1080)
        self.assertFalse({int(n[18:20]) for n in names} & pl.held_out(pl.config()))

    def test_conditions(self):
        self.assertEqual(len(specs.NOISE), 18)
        self.assertEqual(len(specs.SEGMENTS), 9)


if __name__ == "__main__":
    unittest.main()
