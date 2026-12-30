"""Download the published files named in configs/datasets/sources.json and compare their checksums."""
import json
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

from presenq_cpu.utils.files import digest
from presenq_cpu.utils.paths import ROOT

SOURCES = json.loads((ROOT / "configs/datasets/sources.json").read_text())


def matches(path: Path, entry: dict) -> bool:
    kind = "sha256" if "sha256" in entry else "md5"
    return path.is_file() and digest(path, kind) == entry[kind]


def fetch(entry: dict, folder: Path, tries: int = 5) -> str:
    """Resume a partial download, compare the checksum, then give the file its name."""
    target = folder / entry["path"]
    if matches(target, entry):
        return "present"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for k in range(tries):
        have, total = part.stat().st_size if part.exists() else 0, None
        try:
            with urllib.request.urlopen(urllib.request.Request(entry["url"], headers={"Range": f"bytes={have}-"} if have else {}), timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                total = int(r.headers.get("Content-Length") or 0) + (have if r.status == 206 else 0)
                shutil.copyfileobj(r, f, 1 << 20)
        except OSError as e:                              # urllib errors and broken connections
            if getattr(e, "code", None) != 416:           # 416: the part is already complete
                print(f"{target.name}: {e}, trying again", flush=True)
                time.sleep(2 ** k)
                continue
        if matches(part, entry):
            part.rename(target)
            return "downloaded"
        if not total or part.stat().st_size >= total:     # complete but wrong. A short part is resumed
            part.unlink()
    raise SystemExit(f"{target.name}: no file with the published checksum after {tries} tries")


def prepare(name: str, folder: Path):
    source = SOURCES[name]
    un = source.get("unpack")
    if un and matches(folder / un["path"], un):
        print(un["path"], "present")
        return
    for e in source["files"]:
        print(e["path"], fetch(e, folder), flush=True)
    if un:
        with zipfile.ZipFile(folder / source["files"][0]["path"]) as z, z.open(un["member"]) as src, open(folder / un["path"], "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        if not matches(folder / un["path"], un):
            raise SystemExit(f"{un['path']}: checksum differs")
        print(un["path"], "unpacked")
