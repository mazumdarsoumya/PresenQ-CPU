"""Compare newly computed result files with the stored ones.

python -m presenq_cpu.reporting.compare NEW_RESULTS [results]
CSV cells are compared as numbers where possible, NPZ arrays element by element. Manifests are skipped because they hold dates and commits.
"""
import csv
import sys
from pathlib import Path

import numpy as np

LIMIT = 1.1e-6                         # files hold six decimals


def table_gap(a: Path, b: Path) -> float:
    """Largest numeric difference. Infinite when shape, header or text differ."""
    x, y = (list(csv.reader(open(p, newline=""))) for p in (a, b))
    if len(x) != len(y) or any(len(r) != len(s) for r, s in zip(x, y)):
        return float("inf")
    gap = 0.0
    for r, s in zip(x, y):
        for c, d in zip(r, s):
            if c != d:
                try:
                    gap = max(gap, abs(float(c) - float(d)))
                except ValueError:
                    return float("inf")
    return gap


def array_gap(a: Path, b: Path) -> float:
    x, y = np.load(a), np.load(b)
    if set(x.files) != set(y.files):
        return float("inf")
    gap = 0.0
    for k in x.files:
        if x[k].shape != y[k].shape:
            return float("inf")
        if x[k].dtype.kind in "US":
            gap = gap if (x[k] == y[k]).all() else float("inf")
        else:
            gap = max(gap, float(np.abs(x[k].astype(float) - y[k].astype(float)).max(initial=0)))
    return gap


def compare(new, old) -> list:
    """(relative path, largest difference) for every CSV and NPZ file under `new` that `old` also has. The pilot is a copy and does not count."""
    new, old, out = Path(new), Path(old), []
    for p in sorted(new.rglob("*")):
        q = old / p.relative_to(new)
        if q.is_file() and p.suffix in (".csv", ".npz") and p.parent.name != "pilot":
            out.append((str(p.relative_to(new)), (table_gap if p.suffix == ".csv" else array_gap)(p, q)))
    return out


def report(new, old) -> int:
    rows = compare(new, old)
    for name, gap in rows:
        if gap > LIMIT:
            print(f"differs  {name}  {gap:.2g}")
    far = sum(g > LIMIT for _, g in rows)
    print(f"{len(rows)} files compared, {len(rows) - far} equal within {LIMIT:g}, {far} beyond")
    return int(far > 0 or not rows)


if __name__ == "__main__":
    from presenq_cpu.utils.paths import ROOT
    sys.exit(report(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ROOT / "results"))
