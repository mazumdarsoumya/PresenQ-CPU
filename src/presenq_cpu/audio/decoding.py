"""Sound track of an MP4 file."""
from __future__ import annotations


def decode_audio(path: str, sr: int = 16000):
    """Mono sound track at `sr`."""
    import av
    import librosa
    import numpy as np
    with av.open(path) as c:
        s = c.streams.audio[0]
        rate, to = s.codec_context.sample_rate, av.AudioResampler(format="fltp", layout="mono")
        parts = [g.to_ndarray()[0] for f in c.decode(s) for g in to.resample(f)]
    return librosa.resample(np.concatenate(parts), orig_sr=rate, target_sr=sr)
