"""PresenQ-CPU: audio-visual emotion recognition under noise, computed on a CPU."""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("presenq-cpu")
except PackageNotFoundError:          # used from a checkout that was not installed
    __version__ = "unknown"
