"""Is this machine able to run the project, on the CPU only?"""
import importlib.util
import os
import platform
import re
import shutil
import sys
from ctypes.util import find_library
from importlib.metadata import PackageNotFoundError, distributions, version
from pathlib import Path

from presenq_cpu.utils.files import cpu_model, digest
from presenq_cpu.utils.paths import ROOT

GPU_CALL = r"\.cuda\(|device\s*=\s*['\"](cuda|mps)|CUDAExecutionProvider|Delegate\.GPU|import torch"


def pins() -> dict:
    lines = (ROOT / "requirements.txt").read_text().splitlines()
    return dict(l.split("==") for l in lines if "==" in l and not l.startswith("#"))


def checks(data=None):
    """Yield (state, text). States: ok, note, FAIL."""
    yield "ok", f"Python {platform.python_version()} on {platform.system()} {platform.machine()}, {cpu_model()}, {os.cpu_count()} logical CPUs"
    if sys.version_info < (3, 13):
        yield "FAIL", "Python 3.13 is needed, librosa 1.1.0 does not support older versions"
    if platform.system() != "Linux":
        yield "note", "the project was run on Linux only. The timing programs use Linux calls and will not start here"
    for name, want in pins().items():
        try:
            have = version(name)
            yield ("ok" if have == want else "note"), f"{name} {have}" + ("" if have == want else f", the results were made with {want}")
        except PackageNotFoundError:
            yield "FAIL", f"{name} is missing, needed: {want}"
    names = {(d.metadata["Name"] or "").lower() for d in distributions()}
    gpu = names & {"onnxruntime-gpu", "cupy", "tensorrt", "jax-metal"} | {n for n in names if n.startswith("nvidia-")}
    yield ("FAIL", f"GPU packages installed: {', '.join(sorted(gpu))}") if gpu else ("ok", "no GPU package installed")
    if shutil.which("nvidia-smi") or list(Path("/dev").glob("nvidia*")):
        yield "note", "this machine has a graphics device. The code does not use it"
    if importlib.util.find_spec("onnxruntime"):
        import onnxruntime as ort
        yield ("ok" if "CPUExecutionProvider" in ort.get_available_providers() else "FAIL"), f"ONNX Runtime providers {ort.get_available_providers()}, sessions ask for CPUExecutionProvider only"
    hits, sessions = [], []
    for p in sorted((ROOT / "src/presenq_cpu").rglob("*.py")):
        if p.name != "doctor.py":
            t = p.read_text()
            hits += [p.name] if re.search(GPU_CALL, t) else []
            sessions += [p.name for m in re.findall(r"InferenceSession\([^\n]*", t) if 'providers=["CPUExecutionProvider"]' not in m]
    yield ("FAIL", f"GPU calls in {hits + sessions}") if hits + sessions else ("ok", "no GPU call in the source, every ONNX session is limited to the CPU provider")
    if platform.system() == "Linux":
        lost = [n for n in ("EGL", "GLESv2") if not find_library(n)]
        yield ("note", f"system libraries missing: {', '.join(lost)}. MediaPipe loads them when it starts (Debian, Ubuntu: apt install libegl1 libgles2)") if lost else ("ok", "libEGL and libGLESv2 found, which MediaPipe loads even for CPU work")
    if data:
        from presenq_cpu.utils.download import SOURCES
        for f, want in (("models/face_landmarker.task", SOURCES["landmarker"]["files"][0]["sha256"]), ("models/wav2vec2.onnx", SOURCES["wav2vec"]["unpack"]["sha256"])):
            p = Path(data) / f
            yield ("note", f"{p} is not there yet") if not p.exists() else ("ok", f"{f} has the published checksum") if digest(p, "sha256") == want else ("FAIL", f"{f} has a wrong checksum")


def run(data=None) -> int:
    failed = 0
    for state, text in checks(data):
        print(f"{state:5s}{text}")
        failed += state == "FAIL"
    print("ready" if not failed else f"{failed} problem(s)")
    return int(failed > 0)
