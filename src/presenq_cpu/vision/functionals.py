"""Clip-level face features from MediaPipe tracks and, for the pilot, from OpenFace files."""
from __future__ import annotations

import csv
import io

import numpy as np

from presenq_cpu.utils.functionals import _functionals

GAZE = "eyeLook"


def face_functionals(track, names) -> dict:
    import numpy as np

    from presenq_cpu.utils.functionals import _functionals
    ok = np.isfinite(track[:, 0])
    if ok.sum() < 3:
        raise ValueError("face found in fewer than 3 frames")
    t, out = track[ok], {}
    for j, n in enumerate(names):
        if n != "_neutral":
            _functionals(("gaze_" if n.startswith(GAZE) else "bs_") + n, t[:, j], out)
    M = t[:, len(names):].reshape(-1, 4, 4)
    R = M[:, :3, :3]
    for n, v in (("Rx", np.arctan2(R[:, 2, 1], R[:, 2, 2])), ("Ry", np.arcsin(np.clip(-R[:, 2, 0], -1, 1))), ("Rz", np.arctan2(R[:, 1, 0], R[:, 0, 0])),
                 ("Tx", M[:, 0, 3]), ("Ty", M[:, 1, 3]), ("Tz", M[:, 2, 3])):
        _functionals("pose_" + n, v, out)
    out["conf"] = out["valid_rate"] = float(ok.mean())
    return out


MIN_CONFIDENCE = 0.8          # the released tracking files have no "success" column


def face_features(text: str) -> dict:
    """Functionals of an OpenFace 2.1.0 CSV. `conf` is the clip's mean tracking confidence."""
    rows = csv.reader(io.StringIO(text))
    head = [h.strip() for h in next(rows)]
    data = np.array([[float(v) for v in r] for r in rows if r])
    col = {h: data[:, i] for i, h in enumerate(head)}
    ok = col["confidence"] >= MIN_CONFIDENCE
    if ok.sum() < 3:
        raise ValueError("face tracked in fewer than 3 frames")
    out: dict = {}
    for h in head:
        if h.startswith("AU") and h.endswith("_r"):
            _functionals("au_" + h[:4], col[h][ok], out)
        elif h.startswith("AU") and h.endswith("_c"):
            out[f"au_{h[:4]}_rate"] = col[h][ok].mean()
    for h in ("pose_Tx", "pose_Ty", "pose_Tz", "pose_Rx", "pose_Ry", "pose_Rz"):
        _functionals(h, col[h][ok], out)
    for h in ("gaze_angle_x", "gaze_angle_y"):
        _functionals(h, col[h][ok], out)
    out["conf"] = float(col["confidence"].mean())
    out["valid_rate"] = float(ok.mean())
    return out
