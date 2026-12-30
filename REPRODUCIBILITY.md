# Reproducing the study

Four levels, from cheap to expensive. Times marked "measured" were taken on a shared virtual machine with four logical CPUs. All other times are estimates and say so.

## Level 1: installation and a first check

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

```bash
presenq doctor
```

`doctor` compares the installed versions with `requirements.txt`, looks for GPU packages and GPU calls, and checks the system libraries of MediaPipe. It ends with `ready` or a list of problems.

```bash
pytest tests/unit
```

These tests use synthetic numbers only. They say nothing about emotion recognition.

## Level 2: verify the results from saved predictions

```bash
presenq reproduce
```

This runs three independent checks and ends with exit code 0 if all pass (5 s measured):

1. Seven programs in `scripts/` recompute the scores and tests from the saved predictions. They contain their own code for F1, the sign-flip test and Holm's correction.
2. Tables I to V, `numbers.tex` and Figures 1 to 4 are generated in `build/paper` and compared with the files in `results/paper_tables` and `figures`. Tables and numbers must be byte-identical. The figures are byte-identical only with the same fonts and Matplotlib version, so a difference there is reported as a note.
3. The numbers in `results/claims.json` are looked up in the result files.

One part alone:

```bash
presenq reproduce scores
```

The other parts are `tables`, `figures` and `claims`.

```bash
pytest
```

runs all tests, including checksums of every result file (34 s measured while another job was running).

## Level 3: from the recordings

Read [docs/DATASET_CARD.md](docs/DATASET_CARD.md) and [docs/MODEL_CARD.md](docs/MODEL_CARD.md) first. RAVDESS, the wav2vec 2.0 model and TUT Acoustic Scenes are for non-commercial use.

```bash
presenq prepare-data
```

lists the inputs without downloading. To download everything into `data/local`, which git ignores:

```bash
presenq prepare-data all
```

Every file is compared with its published checksum. The videos of the 18 development actors take about 10 GB, the other files about 2 GB. The cafes are read from eight large archives by byte range. The six held-out actors are not on the list.

```bash
presenq extract-features
```

| Step | Program | Time on four logical CPUs |
| --- | --- | --- |
| `sound` | `experiments.sound` | not measured for all actors |
| `clean` | `experiments.pipeline extract` | just under 4 min per actor measured, one process, other jobs running |
| `noise_aware`, `noise_combined` | same names | not recorded |
| `wav2vec` | `experiments.w2v2 features` | not recorded |
| `extra_segments` | `experiments.specs audio` | 50 min measured |
| `video` | `experiments.specs video` | 1 h measured |
| `voices` | `experiments.babble features` | 20 min measured |
| `cafes` | `experiments.cafes features` | 40 min measured |

Steps for which no time was kept are marked as such. Expect several hours in total (estimate). Most steps continue after an interruption, and `--steps` selects single ones.

```bash
presenq train
```

```bash
presenq evaluate
```

`evaluate` writes to `build/results`, never to `results/`, and then compares every new CSV and NPZ file with the stored one. It stops if the refitted systems do not reproduce earlier parts of the study.

| Part | Time, measured with stored features, partly while other jobs ran |
| --- | --- |
| `presenq train` | 311 s |
| `pipeline`, five conditions | 348 s |
| `noise_aware` | 29 s |
| `noise_combined` | 82 s |
| `wav2vec`, main grid | 147 s |
| `wav2vec`, wide grid | more than 20 min, stopped before the end |
| `specs` | 59 s |
| `voices` | 414 s |
| `cafes` | 445 s |

What was verified for this release: models were refitted from the stored features of the study with the code in this repository, on 2026-12-29. All 57 CSV and NPZ files that were made again equal the stored ones digit for digit. The five files of the wide penalty grid, a sensitivity analysis, were not checked this way, because that run was stopped after 20 minutes. The CSV files of timings were not repeated, because timings differ from run to run. For one actor, the sound tracks, the handcrafted audio features and the visual features of all 60 clips were extracted again from the RAVDESS archive. They equal the stored ones exactly. The complete chain from a fresh download was not repeated.

Timing (Linux, nothing else running, 25 minutes measured):

```bash
presenq benchmark
```

New timings will differ from ours, because they depend on the machine.

## Level 4: the held-out test

The six held-out actors (2, 7, 13, 14, 18, 21) were scored once on 2026-12-28. Their stored predictions can be checked:

```bash
python scripts/check_historical_holdout.py results/historical_holdout
```

This recomputes the published numbers. It is no new confirmation. The program that scored them is kept for reading and refuses to run (`presenq_cpu.experiments.sealed score`). Do not tune, train or score anything on these actors and call it confirmatory. A new claim about unseen speakers needs new speakers.

## Seeds

| Seed | Use |
| --- | --- |
| 20261215 | choice of the held-out actors, folds, bootstrap |
| 20261225, 20261226 | noise segments of the training copies and the 18 conditions |
| 20261229 | further segments, order of the timing runs, sensor noise of dark video |
| 20261230 | background voices and their control |
| 20261231 | cafes |
| 20270101, 20270102 | noise of the held-out test and of its rehearsal |

## What can differ

Scores depend on package versions through the solver and the feature code. The pinned versions gave the same labels on every rerun. Nothing has been repeated on Kaggle, Colab, Windows or macOS.

The `git_commit` fields in the manifests refer to the private research repository in which the study was made. Program names in the protocols are the old ones, and [docs/EXPERIMENTAL_PROTOCOL.md](docs/EXPERIMENTAL_PROTOCOL.md) lists the new names.
