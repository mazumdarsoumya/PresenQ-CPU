"""Software tests on synthetic signals. They are no evidence about emotion recognition."""
import unittest

import librosa  # noqa: F401
import numpy as np

from presenq_cpu.experiments import babble


class Babble(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(0)
        self.rec = babble.talkers({c: [r.standard_normal(4000) * k for k in (1, 5)] for c in "abc"}, seconds=8)
        self.y = r.standard_normal(16000 * 3).astype(np.float32) * 0.1

    def test_recording(self):
        self.assertEqual(self.rec.size, 8 * 16000)
        self.assertLessEqual(np.abs(self.rec).max(), 0.9001)

    def test_levels_and_repeatability(self):
        a, b = (babble.signals("c", self.y, self.rec) for _ in range(2))
        self.assertEqual(set(a), {*babble.EXTRA["babble"], *babble.EXTRA["steady"]})
        for k, v in a.items():
            np.testing.assert_array_equal(v, b[k])
            snr = 10 * np.log10(np.mean(self.y.astype(float) ** 2) / np.mean((v.astype(float) - self.y) ** 2))
            self.assertAlmostEqual(snr, int(k[6:]), places=2)

    def test_test_recordings_stay_out_of_training(self):
        self.assertFalse(set(babble.CONDS[1:]) & {*babble.EXTRA["babble"], *babble.EXTRA["steady"], *babble.sp.COPIES})


if __name__ == "__main__":
    unittest.main()
