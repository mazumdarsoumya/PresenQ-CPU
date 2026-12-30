"""Sealed-actor test program and the published system's splits. No recordings are used."""
import json
import tempfile
import unittest
from pathlib import Path

import librosa  # noqa: F401
import sklearn  # noqa: F401

from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.experiments import sealed as sl

ROOT = Path(__file__).resolve().parents[2]


class Sealed(unittest.TestCase):
    def test_gate_refuses_everything_but_a_complete_go_ahead(self):
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            go, good = t / "go.json", {"approved": True, "approved_by": "x", "date": "d", "plan_sha256": pl.digest(ROOT / "docs/protocol/SEALED_TEST_PLAN.md", "sha256"), "models_sha256": "m"}
            with self.assertRaises(SystemExit):
                sl.check_go(go, t, "m")
            for bad in ({"approved": False}, {"approved": "yes"}, {"approved_by": ""}, {"plan_sha256": "0"}, {"models_sha256": "0"}):
                go.write_text(json.dumps({**good, **bad}))
                with self.assertRaises(SystemExit):
                    sl.check_go(go, t, "m")
            go.write_text(json.dumps(good))
            self.assertTrue(sl.check_go(go, t, "m")["approved"])
            (t / "predictions.csv").write_text("x")
            with self.assertRaises(SystemExit):
                sl.check_go(go, t, "m")

    def test_exact_p_values_and_wording(self):
        self.assertEqual(sl.sign_flip([1, 2, 3, 4, 5, 6]), (1 / 64, 2 / 64))
        self.assertGreater(sl.sign_flip([-1, -2, -3, -4, -5, -6])[0], 0.99)
        self.assertIn("confirmed on", sl.verdict(0.1, 0.02, True, 0.05))
        self.assertIn("not confirmed", sl.verdict(0.1, 0.02, False, 0.05))
        self.assertIn("not confirmed", sl.verdict(0.1, 0.06, True, 0.05))
        self.assertIn("not reproduced", sl.verdict(-0.1, 0.9, True, 0.05))

    def test_configuration_names_exactly_the_sealed_actors(self):
        cfg = json.loads(sl.CONFIG.read_text())
        self.assertEqual({int(k) for k in cfg["md5"]}, pl.held_out(pl.config()))
        self.assertEqual(len(sl.noise_conditions(cfg)), 18)


if __name__ == "__main__":
    unittest.main()
