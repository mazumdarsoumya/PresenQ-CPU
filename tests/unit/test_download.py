"""Downloads are checked against the published checksum. Files are served from a local folder."""
import hashlib

import pytest

from presenq_cpu.utils import download


def entry(tmp_path, content=b"abc", want=None):
    (tmp_path / "remote.bin").write_bytes(content)
    return {"url": (tmp_path / "remote.bin").as_uri(), "path": "sub/file.bin", "sha256": want or hashlib.sha256(content).hexdigest()}


def test_file_arrives_under_its_name(tmp_path, monkeypatch):
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    e = entry(tmp_path)
    assert download.fetch(e, tmp_path / "data") == "downloaded"
    assert (tmp_path / "data/sub/file.bin").read_bytes() == b"abc"
    assert download.fetch(e, tmp_path / "data") == "present"


def test_wrong_checksum_leaves_no_file(tmp_path, monkeypatch):
    monkeypatch.setattr(download.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit):
        download.fetch(entry(tmp_path, want="0" * 64), tmp_path / "data", tries=2)
    assert not any((tmp_path / "data/sub").iterdir())


def test_sources_have_checksums_and_no_held_out_actor():
    assert all(("md5" in f) != ("sha256" in f) for s in download.SOURCES.values() for f in s["files"])
    assert {int(f["path"][-6:-4]) for f in download.SOURCES["ravdess"]["files"]}.isdisjoint({2, 7, 13, 14, 18, 21})
