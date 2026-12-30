"""Stored files are the ones the study wrote, and the documents point to files that exist."""
import csv
import hashlib
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUMS = dict(reversed(l.split("  ", 1)) for l in (ROOT / "results/SHA256SUMS").read_text().splitlines())
MANIFESTS = [p for p in sorted((ROOT / "results").rglob("manifest*.json")) if "sha256" in json.loads(p.read_text())]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_checksums_of_all_results():
    here = {p.relative_to(ROOT / "results").as_posix() for p in (ROOT / "results").rglob("*") if p.suffix in (".csv", ".npz", ".json", ".tex")}
    assert here == set(SUMS)
    assert [n for n in SUMS if sha(ROOT / "results" / n) != SUMS[n]] == []


@pytest.mark.parametrize("manifest", MANIFESTS, ids=lambda p: p.relative_to(ROOT / "results").as_posix())
def test_manifest_checksums(manifest):
    want = json.loads(manifest.read_text())["sha256"]
    wrong = [n for n, h in want.items() if (manifest.parent / n).exists() and sha(manifest.parent / n) != h]
    assert wrong == []


def test_benchmark_schema():
    rows = list(csv.DictReader(open(ROOT / "results/development/specs/bench.csv")))
    assert {(r["front_end"], r["cores"], r["stride"]) for r in rows} == {(f, c, s) for f in ("ours", "w2v2") for c in "14" for s in "124"}
    for r in rows:
        assert int(r["timings"]) == 54 and 0 < float(r["p50_ms"]) <= float(r["p95_ms"]) and 0 < float(r["real_time_factor"]) <= float(r["worst_clip_rtf"])
    clips = list(csv.DictReader(open(ROOT / "results/development/specs/bench_clips.csv")))
    assert len(clips) == 12 * 54 and len({r["clip"] for r in clips}) == 18
    m = json.loads((ROOT / "results/development/specs/manifest_bench.json").read_text())
    assert m["cpu"] and m["logical_cpus"] and m["packages"]["onnxruntime"]


@pytest.mark.parametrize("doc", sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*.md") if not {"build", ".venv", "node_modules"} & set(p.relative_to(ROOT).parts) and "protocol" not in p.parts))
def test_links_in_documents(doc):
    p = ROOT / doc
    links = re.findall(r"\]\(([^)#\s]+)[^)]*\)", p.read_text())
    assert [l for l in links if "://" not in l and not l.startswith("mailto:") and not (p.parent / l).exists()] == []


def test_no_restricted_or_private_file():
    bad = {".wav", ".mp4", ".onnx", ".task", ".pkl", ".pem", ".env"}
    skip = {"build", ".venv", ".git", "local"}
    assert [str(p) for p in ROOT.rglob("*") if p.suffix in bad and not skip & set(p.relative_to(ROOT).parts)] == []
