"""Feature sizes, noise levels and CPU settings on synthetic input. No score here is evidence."""
import inspect

import numpy as np
import pytest

from presenq_cpu.audio import wav2vec
from presenq_cpu.audio.handcrafted import audio_features
from presenq_cpu.augmentation.noise import mix, rng_for, spectrum_noise
from presenq_cpu.classifiers.linear import matrix
from presenq_cpu.fusion.dropout import dropout_rows
from presenq_cpu.vision import landmarks
from presenq_cpu.vision.functionals import face_functionals

FACE = ["_neutral", *(f"eyeLook{i}" for i in range(8)), *(f"other{i}" for i in range(43))]      # 52 scores, as the landmarker returns


def rows(n=6):
    r = np.random.default_rng(0)
    track = np.hstack([r.random((9, 52)), np.tile(np.eye(4).ravel(), (9, 1))])
    return [{"audio": audio_features(r.standard_normal(16000) * 0.1), "face": face_functionals(track, FACE)} for _ in range(n)]


def test_feature_and_fusion_sizes_match_the_paper():
    d = rows()
    A, V = matrix(d, "audio")[0], matrix(d, "face")[0]
    assert (A.shape[1], V.shape[1]) == (152, 342)
    assert np.hstack([A, V]).shape == (6, 494)
    assert np.isfinite(A).all() and np.isfinite(V).all()


@pytest.mark.parametrize("snr", [20, 10, 0])
def test_mixing_reaches_the_level_and_repeats(snr):
    r = np.random.default_rng(1)
    y, noise = r.standard_normal(32000).astype(np.float32) * 0.1, r.standard_normal(160000)
    a, b = (mix(y, noise, snr, rng_for("clip", "tag", 5)) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    assert 10 * np.log10(np.mean(y.astype(float) ** 2) / np.mean((a.astype(float) - y) ** 2)) == pytest.approx(snr, abs=0.01)
    assert not np.array_equal(a, mix(y, noise, snr, rng_for("other clip", "tag", 5)))


def test_stationary_noise_keeps_the_spectrum_and_loses_the_modulation():
    r, t = np.random.default_rng(2), np.arange(160000) / 16000
    talk = r.standard_normal(t.size) * (1 + np.sin(2 * np.pi * 4 * t))
    level = lambda x: np.std(np.sqrt((x[:160000].reshape(-1, 800) ** 2).mean(1))) / np.sqrt(np.mean(x ** 2))
    n = spectrum_noise(t.size, talk, r)
    assert n.mean() == pytest.approx(0, abs=0.05)
    assert np.mean(n ** 2) > 0
    assert level(n) < level(talk) / 5


def test_dropout_rows_hide_one_modality_at_a_time():
    A, V = np.arange(6.0).reshape(3, 2), np.ones((3, 1)) * [[1], [2], [6]]
    X = dropout_rows(A, V)
    assert X.shape == (9, 3)
    assert (X[3:6, :2] == A.mean(0)).all() and (X[6:, 2] == 3).all()


def test_the_networks_are_opened_for_the_cpu_only():
    assert 'providers=["CPUExecutionProvider"]' in inspect.getsource(wav2vec.session)
    assert "Delegate.CPU" in inspect.getsource(landmarks.track_face)


def test_a_session_uses_the_cpu_provider_and_the_threads_asked_for(monkeypatch):
    import onnxruntime as ort
    seen = {}
    monkeypatch.setattr(ort, "InferenceSession", lambda path, o, providers: seen.update(threads=o.intra_op_num_threads, providers=providers))
    wav2vec.session("model.onnx", 4)
    assert seen == {"threads": 4, "providers": ["CPUExecutionProvider"]}
