"""The 152 handcrafted speech features: MFCC, spectrum, energy, pitch and pauses."""
from __future__ import annotations

import numpy as np

from presenq_cpu.utils.functionals import _functionals

HOP = 160
N_FFT = 512


def audio_features(y: np.ndarray, sr: int = 16000) -> dict:
    """Functionals over the active part of a mono signal (librosa and NumPy only)."""
    import librosa
    y = np.asarray(y, dtype=np.float32)
    if y.size < N_FFT * 2 or not np.isfinite(y).all():
        raise ValueError("audio too short or not finite")
    y, _ = librosa.effects.trim(y, top_db=35, frame_length=N_FFT, hop_length=HOP)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP)) ** 2
    mel = librosa.feature.melspectrogram(S=S, sr=sr, n_mels=40)
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel, ref=1.0), n_mfcc=20)
    mag = np.sqrt(S)
    out: dict = {}
    for i, row in enumerate(mfcc):
        _functionals(f"mfcc_{i}", row, out)
    _functionals("spec_centroid", librosa.feature.spectral_centroid(S=mag, sr=sr)[0], out)
    _functionals("spec_rolloff", librosa.feature.spectral_rolloff(S=mag, sr=sr)[0], out)
    _functionals("spec_flatness", np.log(librosa.feature.spectral_flatness(S=mag)[0] + 1e-10), out)
    db = 10 * np.log10(S.mean(axis=0) + 1e-10)
    _functionals("pros_energy", db, out)
    f0 = librosa.yin(y, fmin=65, fmax=600, sr=sr, frame_length=1024, hop_length=HOP)
    n = min(len(f0), len(db))
    active = db[:n] > db.max() - 30
    _functionals("pros_logf0", np.log2(f0[:n][active]), out)
    out["pros_duration"] = y.size / sr
    out["pros_pause_ratio"] = 1.0 - float(active.mean())
    return out
