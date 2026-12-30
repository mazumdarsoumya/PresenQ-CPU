"""The command line and a complete run on synthetic numbers. No score here is evidence."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from presenq_cpu import evaluation as ev
from presenq_cpu import workflow
from presenq_cpu.cli import main
from presenq_cpu.doctor import checks
from presenq_cpu.reporting.compare import compare
from presenq_cpu.utils.files import write_csv

ROOT = Path(__file__).resolve().parents[2]


def test_help_of_every_command(capsys):
    for c in ([], ["doctor"], ["prepare-data"], ["extract-features"], ["train"], ["evaluate"], ["benchmark"], ["reproduce"]):
        with pytest.raises(SystemExit) as e:
            main([*c, "--help"])
        assert e.value.code == 0
    assert "usage: presenq" in capsys.readouterr().out


def test_doctor_finds_no_problem_with_the_cpu_setup():
    assert [t for s, t in checks() if s == "FAIL"] == []


def test_dry_runs_print_real_programs(tmp_path, capsys):
    for c in (["extract-features"], ["train"], ["evaluate", "--out", str(tmp_path / "r")], ["benchmark", "--out", str(tmp_path / "r")], ["prepare-data", "all"]):
        assert main([*c, "--data", str(tmp_path), "--dry-run"]) == 0
    text = capsys.readouterr().out
    modules = {l.split("-m ")[1].split()[0] for l in text.splitlines() if l.startswith("+ python")}
    assert len(modules) == 8
    assert all((ROOT / "src" / (m.replace(".", "/") + ".py")).is_file() for m in modules)
    assert "Video_Speech_Actor_07" not in text


def test_programs_accept_the_arguments_of_the_workflow(tmp_path):
    calls = [c for s in ("noise_aware", "noise_combined", "wav2vec", "extra_segments", "video", "voices", "cafes") for c in workflow.feature_calls(s, tmp_path)] + workflow.train_calls(tmp_path)
    calls += [c for e in workflow.EVALUATIONS for c in workflow.evaluation_calls(e, tmp_path, tmp_path)] + workflow.benchmark_calls(tmp_path, tmp_path)
    import importlib
    for c in calls:
        m = importlib.import_module(c[3])
        old, sys.argv = sys.argv, ["x", *c[4:], "--help"]
        try:
            with pytest.raises(SystemExit) as e:
                m.main()
            assert e.value.code == 0
        finally:
            sys.argv = old


def test_stored_results_are_never_the_target():
    for c in ("evaluate", "benchmark"):
        with pytest.raises(SystemExit, match="another folder"):
            main([c, "--out", str(ROOT / "results")])


def test_a_program_that_fails_stops_the_chain(tmp_path):
    assert main(["train", "--data", str(tmp_path)]) != 0


def test_learnable_numbers_are_learned_across_actors():
    r = np.random.default_rng(3)
    rows = [{"actor": a, "emotion": e, "audio": {"mfcc_0": e + r.normal() * 0.05, "pros_x": r.normal()}, "face": {"bs_0": -e + r.normal() * 0.05, "conf": 1.0}} for a in range(9) for e in range(1, 9) for _ in range(2)]
    cfg = {"outer_folds": 3, "inner_folds": 2, "C_grid_lr": [10.0], "C_grid_svm": [1.0], "bootstrap": 20}
    res = ev.run_cv(rows, cfg, 1, ablations=False)
    table = {t["system"]: t for t in ev.score(res, cfg, 1)[0]}
    assert table["early_lr"]["macro_f1"] > 0.8
    for p in res["prob"].values():
        np.testing.assert_allclose(p.sum(1), 1)


def test_comparison_sees_changes(tmp_path):
    for d, v in (("a", 0.5), ("b", 0.5000004), ("c", 0.6)):
        (tmp_path / d).mkdir()
        write_csv(tmp_path / d / "x.csv", [{"system": "s", "f1": v}])
    assert compare(tmp_path / "a", tmp_path / "b")[0][1] < 1.1e-6
    assert compare(tmp_path / "a", tmp_path / "c")[0][1] == pytest.approx(0.1)


@pytest.mark.parametrize("name", ["PresenQ_CPU_Quickstart", "PresenQ_CPU_Kaggle", "PresenQ_CPU_Colab"])
def test_notebooks_are_valid_and_hold_no_key(name):
    import ast
    nb = json.loads((ROOT / f"notebooks/{name}.ipynb").read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for c in code:
        ast.parse("\n".join("pass" if l.lstrip().startswith(("!", "%")) else l for l in c.splitlines()))
    assert not any(w in "\n".join(code).lower() for w in ("api_key", "token", "password", "cuda", "/home/"))


def test_entry_point():
    r = subprocess.run([sys.executable, "-m", "presenq_cpu.cli", "--version"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip()
