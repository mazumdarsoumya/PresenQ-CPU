"""End-to-end pipeline. Inputs are synthetic and test software only."""
import argparse
import tempfile
import unittest
import zipfile
from pathlib import Path

import av
import librosa  # noqa: F401
import numpy as np
import sklearn  # noqa: F401

from presenq_cpu import evaluation as ev
from presenq_cpu.experiments import pipeline as pl

NAMES = ["_neutral", "jawOpen", "eyeLookInLeft", "mouthSmileLeft"]


def track(n, yaw=0.0):
    M = np.eye(4)
    M[:3, :3] = [[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]]
    M[:3, 3] = (1, 2, -30)
    return np.hstack([np.tile([0.0, 0.2, 0.3, 0.4], (n, 1)), np.tile(M.ravel(), (n, 1))])


class Pipeline(unittest.TestCase):
    def test_functionals_groups_pose_and_missing_faces(self):
        t = track(20, 0.3)
        t[:5] = np.nan
        f = pl.face_functionals(t, NAMES)
        self.assertAlmostEqual(f["pose_Ry_mean"], 0.3)
        self.assertAlmostEqual(f["pose_Tz_mean"], -30)
        self.assertAlmostEqual(f["conf"], 0.75)
        self.assertAlmostEqual(f["bs_jawOpen_mean"], 0.2)
        self.assertIn("gaze_eyeLookInLeft_mean", f)
        self.assertFalse(any("neutral" in k for k in f))
        t[2:] = np.nan
        with self.assertRaises(ValueError):
            pl.face_functionals(t, NAMES)

    def test_feature_groups_reach_the_model_and_the_ablation(self):
        rows = [{"face": pl.face_functionals(track(9), NAMES)}]
        full, names = ev.matrix(rows, "face")
        self.assertEqual(full.shape[1], (3 + 6) * 6)
        self.assertEqual(ev.matrix(rows, "face", "bs_")[0].shape[1], (1 + 6) * 6)
        self.assertNotIn("conf", names)

    def test_sound_track_is_decoded_to_16_khz(self):
        with tempfile.TemporaryDirectory() as d:
            p = str(Path(d) / "x.mp4")
            y = (0.3 * np.sin(2 * np.pi * 440 * np.arange(96000) / 48000)).astype(np.float32)
            with av.open(p, "w") as c:
                s = c.add_stream("aac", rate=48000, layout="mono")
                for i in range(0, y.size - 1023, 1024):
                    fr = av.AudioFrame.from_ndarray(y[None, i:i + 1024], format="fltp", layout="mono")
                    fr.sample_rate, fr.pts = 48000, i
                    c.mux(s.encode(fr))
                c.mux(s.encode(None))
            z = pl.decode_audio(p)
        self.assertAlmostEqual(z.size / 16000, 2, delta=0.1)
        self.assertAlmostEqual(np.fft.rfftfreq(z.size, 1 / 16000)[np.abs(np.fft.rfft(z)).argmax()], 440, delta=2)

    def test_sealed_actors_are_refused_and_not_listed(self):
        cfg = pl.config()
        held = pl.held_out(cfg)
        self.assertEqual(held, {2, 7, 13, 14, 18, 21})
        self.assertFalse(held & {int(k) for k in cfg["sources"]["md5"]})
        self.assertEqual(len(cfg["sources"]["md5"]), 18)
        with tempfile.TemporaryDirectory() as d:
            arc, model = Path(d) / "a.zip", Path(d) / "m.task"
            with zipfile.ZipFile(arc, "w") as z:
                z.writestr("Actor_02/01-01-01-01-01-01-02.mp4", b"x")
            model.write_bytes(b"m")
            keep, pl.digest = pl.digest, lambda p, k: cfg["landmarker_sha256"]
            try:
                with self.assertRaisesRegex(SystemExit, "sealed"):
                    pl.cmd_extract(argparse.Namespace(archive=str(arc), landmarker=str(model), cache=d))
            finally:
                pl.digest = keep


if __name__ == "__main__":
    unittest.main()
