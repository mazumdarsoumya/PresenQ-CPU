# Audit of the research repository

Made on 2026-12-29 before this release directory was filled. The study was developed in a private research repository with 56 commits and 446 tracked files (16 MB). Nothing there was deleted, moved or rewritten. This directory holds a selection.

## What was taken over

| Material in the research repository | Files | Class | Decision |
| --- | --- | --- | --- |
| `presenq_cpu/` | 22 | essential | functions moved to `src/presenq_cpu/`. Two modules left out: draft figures of a longer paper, and a comparison with a published network that was dropped before it ran |
| `configs/cpu_v1/` | 8 | essential, frozen | copied unchanged |
| `results/cpu_v1/`, `sealed*/` | 139 | essential, historical | copied unchanged except paths in README files. One file stays behind: the fitted classifiers of the held-out test (`models.pkl`) |
| protocols and test plan | 4 | essential, frozen | copied unchanged to `docs/protocol/` |
| tables, numbers and figures of the manuscript | 10 | generated | copied, and generated again to compare |
| `tools/check_*.py` | 7 used | essential | copied to `scripts/` with new paths |
| tests of the study | 9 used | essential | moved to `tests/unit/` |

## What stays private

| Material | Class | Reason |
| --- | --- | --- |
| manuscripts and earlier versions in `paper/` | restricted for now | review and preprint rules are not settled |
| conference template and class files | restricted | property of their owners |
| `review/` | historical | review letters and evidence, some with paths of the working machine |
| `research/sophias/`, `research/3mt_french/`, `presenq_sophias/` | unsuitable | applications for other datasets, among them a licence agreement and contact data of other people |
| `presenq_core/`, `configs/m00/`, part of the tests | unrelated | a video codec, another part of the research programme |
| 15 folders with only a one-line README | duplicated | stubs with identical content |
| six notebooks for Kaggle and Colab, two of them in two copies | duplicated | replaced by the three notebooks here |
| fitted classifiers | restricted | fitted on RAVDESS features (non-commercial), and pickle files can run code |

## Sensitive content

- All tracked files and the complete git history were searched with patterns for common access tokens, private keys and passwords. None was found. A pattern search can miss unusual formats.
- No recording, model weight or `.env` file was ever tracked.
- Personal contact data occur in the manuscript, in application drafts and in the metadata of one commit. None of it was copied. The release names the author, the affiliation and the ORCID, as the author asked.

The history was not rewritten. The release should start with a new history instead.

## Gap found

The step that writes the sound tracks for the noise experiments existed only as an uncommitted script. It is now `src/presenq_cpu/experiments/sound.py`. For the one actor that was tested, its output equals the file used in the study sample by sample.
