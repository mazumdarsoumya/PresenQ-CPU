"""Frozen wav2vec 2.0 through ONNX Runtime, CPU provider only."""
from __future__ import annotations

import numpy as np


def session(model, threads=1):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(model), o, providers=["CPUExecutionProvider"])


def embed(s, y):
    return s.run(["hidden_states"], {"signal": np.asarray(y, np.float32)[None]})[0][0]
