"""Sound tracks and videos of the development actors, taken from the RAVDESS archives.

python -m presenq_cpu.experiments.sound --archive Video_Speech_Actor_01.zip --out DIR [--videos DIR]
Writes DIR/01.npz with the 16 kHz mono track of each of the 60 clips. The programs with `--sound` read these files.
"""
from __future__ import annotations

import argparse
import json
import zipfile
import zlib
from pathlib import Path

import numpy as np

from presenq_cpu.audio.decoding import decode_audio
from presenq_cpu.experiments import pipeline as pl
from presenq_cpu.utils.paths import ROOT
from presenq_cpu.utils.ravdess import parse_name


def main():
    ap = argparse.ArgumentParser(prog="presenq_cpu.experiments.sound")
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--videos", help="also keep the MP4 files here")
    a = ap.parse_args()
    cfg, want = pl.config(), json.loads((ROOT / "data/manifests/ravdess_video_crc.json").read_text())["files"]
    out, videos = Path(a.out), Path(a.videos) if a.videos else Path(a.out) / "tmp_videos"
    with zipfile.ZipFile(a.archive) as z:
        members = sorted(m for m in z.namelist() if m.endswith(".mp4") and Path(m).name.startswith("01-01"))
        actors = {parse_name(m)["actor"] for m in members}
        if len(actors) != 1 or actors & pl.held_out(cfg):
            raise SystemExit("refused: one development actor per archive, and never a held-out actor")
        actor = actors.pop()
        if pl.digest(a.archive, "md5") != cfg["sources"]["md5"][str(actor)]:
            raise SystemExit("MD5 differs from the published Zenodo value")
        out.mkdir(parents=True, exist_ok=True)
        videos.mkdir(parents=True, exist_ok=True)
        tracks = {}
        for m in members:
            data, p = z.read(m), videos / Path(m).name
            if [len(data), zlib.crc32(data)] != want[p.name]:
                raise SystemExit(f"{p.name}: size or checksum differs from the manifest")
            p.write_bytes(data)
            tracks[parse_name(m)["clip"]] = decode_audio(str(p), cfg["sample_rate"]).astype(np.float32)
            if not a.videos:
                p.unlink()
    if len(tracks) != 60:
        raise SystemExit(f"actor {actor}: {len(tracks)} clips instead of 60")
    np.savez(out / f"{actor:02d}.part.npz", **tracks)
    (out / f"{actor:02d}.part.npz").rename(out / f"{actor:02d}.npz")
    if not a.videos:
        videos.rmdir()
    print(f"actor {actor}: {len(tracks)} sound tracks")


if __name__ == "__main__":
    main()
