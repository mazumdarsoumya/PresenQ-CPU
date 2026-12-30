"""Additive noise at a chosen level, spectrum-matched stationary noise and reverberation."""
from __future__ import annotations

import hashlib

import numpy as np


def rng_for(clip: str, tag: str, seed: int):
    return np.random.default_rng(int(hashlib.sha256(f"{seed}|{clip}|{tag}".encode()).hexdigest()[:15], 16))


def mix(y, noise, snr_db: float, rng) -> np.ndarray:
    """Add a random stretch of `noise` (None: white) at the given whole-clip signal-to-noise ratio."""
    if noise is None:
        n = rng.standard_normal(y.size)
    else:
        a = rng.integers(0, noise.size - y.size)
        n = noise[a:a + y.size].astype(float)
        n = n - n.mean()
    return (y + n * np.sqrt(np.mean(y.astype(float) ** 2) / (np.mean(n ** 2) * 10 ** (snr_db / 10)))).astype(np.float32)


def reverberate(y, t60: float, rng, sr: int = 16000) -> np.ndarray:
    from scipy.signal import fftconvolve
    t = np.arange(int(t60 * sr)) / sr
    h = rng.standard_normal(t.size) * 10 ** (-3 * t / t60)
    h *= 1 / np.sqrt((h ** 2).sum())                          # as much reflected as direct energy
    h[0] = 1.0
    z = fftconvolve(y, h)[: y.size]
    return (z * np.sqrt(np.mean(y ** 2) / np.mean(z ** 2))).astype(np.float32)


def add_noise(y, snr_db: float, seed: int):
    noise = np.random.default_rng(seed).standard_normal(y.size)
    scale = np.sqrt(np.mean(y ** 2) / (np.mean(noise ** 2) * 10 ** (snr_db / 10)))
    return (y + scale * noise).astype(np.float32)


def spectrum_noise(n: int, reference, rng) -> np.ndarray:
    """Stationary Gaussian noise with the long-term spectrum of `reference`."""
    from scipy.signal import welch
    f, p = welch(reference.astype(float), 16000, nperseg=1024)
    z = np.fft.rfft(rng.standard_normal(n)) * np.sqrt(np.interp(np.fft.rfftfreq(n, 1 / 16000), f, p))
    return np.fft.irfft(z, n)
