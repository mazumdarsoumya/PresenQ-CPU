"""Clip-level audio and face-tracking features for the CPU V1.0 pilot.

Every feature name starts with a group prefix so ablations can remove a group:
mfcc_, spec_, pros_ (pitch, energy, pauses), au_, pose_, gaze_. Temporal functionals end in
_dstd (standard deviation of the frame difference) or _slope.
"""
from __future__ import annotations

import io
import warnings
import zipfile

from presenq_cpu.audio.handcrafted import HOP, N_FFT, audio_features  # noqa: F401, other programs read these names through this module
from presenq_cpu.utils.functionals import _functionals  # noqa: F401, other programs read these names through this module
from presenq_cpu.utils.ravdess import EMOTIONS, parse_name  # noqa: F401, other programs read these names through this module
from presenq_cpu.vision.functionals import MIN_CONFIDENCE, face_features  # noqa: F401, other programs read these names through this module


def _one(job):
    kind, archive, member, sr = job
    meta = parse_name(member)
    with zipfile.ZipFile(archive) as z:
        raw = z.read(member)
    if kind == "face":
        return meta, face_features(raw.decode())
    import librosa
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y, _ = librosa.load(io.BytesIO(raw), sr=sr, mono=True)
    return meta, audio_features(y, sr)


def build_table(audio_zip: str, face_zip: str, skip_actors: set, sr: int, workers: int = 4):
    """Return (rows, problems). Clips of `skip_actors` are never opened."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = []
    for kind, arc in (("audio", audio_zip), ("face", face_zip)):
        with zipfile.ZipFile(arc) as z:
            for m in z.namelist():
                if not m.lower().endswith((".wav", ".csv")):
                    continue
                d = parse_name(m)
                if d["channel"] == 1 and d["actor"] not in skip_actors:
                    jobs.append((kind, arc, m, sr))
    table: dict = {}
    with ProcessPoolExecutor(workers) as ex:
        for job, (meta, f) in zip(jobs, ex.map(_one, jobs, chunksize=16)):
            row = table.setdefault(meta["clip"], {k: meta[k] for k in
                                   ("clip", "actor", "emotion", "intensity", "statement", "repetition")})
            row[job[0]] = f
    complete = [r for _, r in sorted(table.items()) if "audio" in r and "face" in r]
    problems = [r["clip"] for r in table.values() if not ("audio" in r and "face" in r)]
    return complete, problems
