"""Software tests on synthetic numbers. They are no evidence about emotion recognition."""
import unittest

from presenq_cpu.experiments import cafes


class Cafes(unittest.TestCase):
    def test_sign_flip_with_twelve_cafes(self):
        s = {c: {cafes.VOICES: 0.7 + i / 1000, cafes.FIRST: 0.6, cafes.STEADY: 0.6, "visual": 0.6, cafes.HAND: 0.7 + (i % 2) / 100} for i, c in enumerate(cafes.CAFES)}
        r = cafes.cafe_tests(s)
        self.assertAlmostEqual(r[0]["p"], 2 / 4096)
        self.assertAlmostEqual(r[0]["p_holm"], 8 / 4096)
        self.assertEqual(r[0]["cafes_better"], 12)
        self.assertGreater(r[3]["p_holm"], 0.05)

    def test_twelve_places(self):
        self.assertEqual(len(set(cafes.CAFES)), 12)


if __name__ == "__main__":
    unittest.main()
