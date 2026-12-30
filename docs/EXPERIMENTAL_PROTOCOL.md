# Experimental protocol

The protocols are kept unchanged in `docs/protocol`:

| File | Content | Frozen |
| --- | --- | --- |
| [historical_protocol.md](protocol/historical_protocol.md) | pilot and amendments 1 to 10 | 2026-12-24, amendments dated in the file |
| [SEALED_TEST_PLAN.md](protocol/SEALED_TEST_PLAN.md) | plan of the single test on six held-out actors | before the test of 2026-12-28 |
| [SEALED_GO.json](protocol/SEALED_GO.json) | the author's go-ahead with checksums of plan and models | 2026-12-28 |
| [specs_protocol.md](protocol/specs_protocol.md) | parts A to H for the paper, with a log of deviations | 2026-12-29, parts G and H later the same day |

"Frozen" means committed to the private research repository before the runs described. There was no external registration. Every experiment after the pilot was planned with knowledge of earlier results on the same 18 actors, and part A to H were written after the held-out test.

## Rules in short

- 24 actors. Three male and three female ones were drawn with a fixed seed and set aside. The other 18 are the development actors.
- Six outer folds of three actors each, five inner folds for the penalty and the fusion weights. Scaling is fitted on training actors.
- Noise for training and for testing comes from different recordings.
- Primary measure: macro F1 over pooled out-of-fold predictions.
- The held-out actors were scored once, with seven systems and two one-sided tests fixed beforehand.
- Negative results are reported. The adaptive gate lost both planned comparisons, and voices in training did not help the handcrafted system.

A statement in the plan needs a correction, which is repeated here. Only the videos of the held-out actors were kept away until the test. Two archives downloaded for the pilot (WAV files, OpenFace tracks) contained all 24 actors. Every program skipped the six, and no result from before the test holds a row for them (`results/historical_holdout/README.md`).

## Names in the protocols and names here

| Protocol | This repository |
| --- | --- |
| `presenq_cpu/<program>.py`, `python -m presenq_cpu.<program>` | `python -m presenq_cpu.experiments.<program>` |
| `presenq_cpu/specs_paper.py`, `paper_tables.py`, `ieeeconf_paper.py` | `presenq_cpu.reporting.<name>` |
| `presenq_cpu/benchmark.py` | `presenq_cpu.benchmarking.pilot_benchmark` |
| `configs/cpu_v1/` | `configs/experiments/`, `configs/models/w2v2.json`, `data/manifests/ravdess_video_crc.json` |
| `results/cpu_v1/` | `results/development/`, and `results/acoustic_environments/specs_cafes/` |
| `results/sealed/`, `sealed_design/`, `sealed_rehearsal/` | `results/historical_holdout/`, with `design/` and `rehearsal/` |
| `research/SEALED_*`, `EXPERIMENTAL_PROTOCOL.md` | `docs/protocol/` |
| `tools/check_*.py` | `scripts/check_*.py` |

One page per experiment, with commands and result files: [../experiments/README.md](../experiments/README.md).
