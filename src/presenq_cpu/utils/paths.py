"""Folder of the checkout. Configurations, protocols and saved results live there, outside the package."""
import os
from pathlib import Path


def find_root() -> Path:
    """PRESENQ_ROOT if set, else the first folder with configs/ and results/ above this file or the working directory."""
    if os.environ.get("PRESENQ_ROOT"):
        return Path(os.environ["PRESENQ_ROOT"]).resolve()
    for start in (Path(__file__).resolve(), Path.cwd() / "x"):
        for p in start.parents:
            if (p / "configs/experiments/pipeline.json").is_file():
                return p
    raise RuntimeError("the PresenQ-CPU checkout was not found: install with 'pip install -e .' from the checkout or set PRESENQ_ROOT")


ROOT = find_root()
