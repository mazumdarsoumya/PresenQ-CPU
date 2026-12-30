"""Peak memory of one process."""
from __future__ import annotations


# ---------- part A: the complete program ----------
def peak_mb() -> float:
    """Peak resident memory of this process alone. ru_maxrss would also carry the peak of the process that started it."""
    return int(next(x for x in open("/proc/self/status") if x.startswith("VmHWM")).split()[1]) / 1024
