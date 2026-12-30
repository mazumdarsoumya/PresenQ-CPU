"""The order of the programs and the folders they share.

    DATA/models      face_landmarker.task, wav2vec2.onnx
    DATA/ravdess     archives/, videos/, sound/, cache/ (features of the clean clips and 18 clips for timing)
    DATA/demand, DATA/speech_commands, DATA/cafes
    DATA/work        features of all noisy versions and the fitted models
"""
from __future__ import annotations

import json
from pathlib import Path

from presenq_cpu.utils.paths import ROOT

EXPERIMENT = "presenq_cpu.experiments."
CHECKS = (("noise_aware", "results/development/noise_aware"), ("noise_combined", "results/development/noise_combined"), ("historical_holdout", "results/historical_holdout"), ("w2v2",), ("specs",), ("babble",), ("cafes",))
FEATURE_STEPS = ("sound", "clean", "noise_aware", "noise_combined", "wav2vec", "extra_segments", "video", "voices", "cafes")
EVALUATIONS = ("pipeline", "noise_aware", "noise_combined", "wav2vec", "specs", "voices", "cafes")


def places(data) -> dict:
    d = Path(data).resolve()
    return {"model": d / "models/wav2vec2.onnx", "landmarker": d / "models/face_landmarker.task", "archives": d / "ravdess/archives", "videos": d / "ravdess/videos", "sound": d / "ravdess/sound", "cache": d / "ravdess/cache",
            "demand": d / "demand", "speech": d / "speech_commands/speech_commands_test_set_v0.02.tar.gz", "noise": d / "cafes", "work": d / "work"}


def call(program: str, command: str | None, p: dict, *names, **extra) -> list:
    """Arguments for `python`. `names` are entries of places()."""
    out = ["-W", "ignore", "-m", EXPERIMENT + program] + ([command] if command else [])
    for n in names:
        out += ["--" + n, str(p[n])]
    for k, v in extra.items():
        out += ["--" + k, str(v)]
    return out


def actors() -> list:
    return sorted(int(k) for k in json.loads((ROOT / "configs/experiments/pipeline.json").read_text())["sources"]["md5"])


def feature_calls(step: str, data) -> list:
    p = places(data)
    archive = lambda a: p["archives"] / f"Video_Speech_Actor_{a:02d}.zip"
    if step == "sound":
        return [call("sound", None, p, "videos", archive=archive(a), out=p["sound"]) for a in actors() if not (p["sound"] / f"{a:02d}.npz").exists()]
    if step == "clean":
        return [call("pipeline", "extract", p, "landmarker", "cache", archive=archive(a)) for a in actors() if not (p["cache"] / f"actor_{a:02d}.pkl").exists()]
    return {"noise_aware": [call("noise_aware", "features", p, "sound", "demand", "cache", "work")],
            "noise_combined": [call("noise_combined", "features", p, "sound", "demand", "work")],
            "wav2vec": [call("w2v2", "features", p, "model", "sound", "demand", "work")],
            "extra_segments": [call("specs", "audio", p, "cache", "work", "model", "landmarker", "sound", "demand")],
            "video": [call("specs", "video", p, "cache", "work", "model", "landmarker", "videos")],
            "voices": [call("babble", "features", p, "model", "sound", "speech", "work")],
            "cafes": [call("cafes", "features", p, "model", "sound", "noise", "work")]}[step]


def train_calls(data) -> list:
    return [call("specs", "fit", places(data), "cache", "work")]


def evaluation_calls(name: str, data, out) -> list:
    p, dev, far = places(data), Path(out).resolve() / "development", Path(out).resolve() / "acoustic_environments"
    return {"pipeline": [call("pipeline", "run", p, "cache", out=dev / "pipeline", condition=c) for c in ("clean", "snr20", "snr10", "snr0", "stride4")],
            "noise_aware": [call("noise_aware", "run", p, "cache", "work", out=dev / "noise_aware")],
            "noise_combined": [call("noise_combined", "run", p, "cache", "work", out=dev / "noise_combined")],
            "wav2vec": [call("w2v2", "run", p, "cache", "work", out=dev / "w2v2", grid=g) for g in ("main", "wide")],
            "specs": [call("specs", "score", p, "cache", "work", "demand", out=dev / "specs")],
            "voices": [call("babble", "run", p, "cache", "work", out=dev / "specs_babble")],
            "cafes": [call("cafes", "run", p, "cache", "noise", "work", out=far / "specs_cafes")]}[name]


def benchmark_calls(data, out) -> list:
    """Time first, memory afterwards. Nothing else may run on the machine meanwhile."""
    return [call("specs", c, places(data), "cache", "work", "model", "landmarker", out=Path(out).resolve() / "development/specs") for c in ("bench", "memory")]
