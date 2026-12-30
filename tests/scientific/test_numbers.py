"""Saved results, tables and claims agree with each other."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from presenq_cpu import evaluation as ev
from presenq_cpu.reporting import claims, reproduce
from presenq_cpu.workflow import CHECKS

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("check", CHECKS, ids=lambda c: c[0])
def test_independent_recomputation(check):
    r = subprocess.run([sys.executable, f"scripts/check_{check[0]}.py", *check[1:]], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]


def test_every_claim_equals_its_file():
    assert [c["claim"] for c in claims.load() if not claims.holds(c)] == []


def test_claim_map_document_is_current():
    assert claims.table() in claims.DOC.read_text()


def test_tables_and_numbers_are_reproduced(tmp_path, capsys):
    assert reproduce.paper(tmp_path) == 0
    assert sorted(p.name for p in (tmp_path / "figures").iterdir()) == sorted(f"{f}.pdf" for f in reproduce.FIGURES)
    assert all(p.stat().st_size > 5000 for p in (tmp_path / "figures").iterdir())


def test_exact_test_against_a_hand_count():
    assert ev.sign_flip_p(np.array([1.0, 2.0, 3.0])) == 2 / 8
    r = ev.compare({"a": np.arange(1.0, 9), "b": np.zeros(8), "c": np.r_[np.arange(1.0, 8), -8]}, [("a", "b"), ("c", "b")])
    assert r[0]["p_holm"] == pytest.approx(4 / 256)
    assert r[1]["p_holm"] >= r[1]["p"]
