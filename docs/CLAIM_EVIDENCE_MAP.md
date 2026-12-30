# Claims and evidence

The table is written from `results/claims.json` by `python -m presenq_cpu.reporting.claims --write`. `presenq reproduce claims` looks up each value in its file. The JSON file also names the configuration, the partition and the prediction file of each claim.

"Description" means that no test was planned for the value. "Planned test" means that the comparison was fixed before its run, on development actors unless the row says otherwise. Only the rows on held-out actors concern unseen speakers.

<!-- table start -->
| Claim | Value | Result file (row; column) | Kind | Program | Shown in |
| --- | --- | --- | --- | --- | --- |
| Visual only: macro F1, clean clips | 0.612 | `development/specs/summary.csv` (system = visual; clean) | description | `specs score` | Table I |
| Visual only: macro F1, mean of 18 noise conditions | 0.612 | `development/specs/summary.csv` (system = visual; noise_mean) | description | `specs score` | Table I |
| Visual only: macro F1, worst of 18 noise conditions | 0.612 | `development/specs/summary.csv` (system = visual; worst) | description | `specs score` | Table I |
| Handcrafted, early fusion, noise augmentation: macro F1, clean clips | 0.681 | `development/specs/summary.csv` (system = ours_early_noisy; clean) | description | `specs score` | Table I |
| Handcrafted, early fusion, noise augmentation: macro F1, mean of 18 noise conditions | 0.660 | `development/specs/summary.csv` (system = ours_early_noisy; noise_mean) | description | `specs score` | Table I |
| Handcrafted, early fusion, noise augmentation: macro F1, worst of 18 noise conditions | 0.644 | `development/specs/summary.csv` (system = ours_early_noisy; worst) | description | `specs score` | Table I |
| Handcrafted, reliability weighting: macro F1, clean clips | 0.671 | `development/specs/summary.csv` (system = ours_reliability_noisy; clean) | description | `specs score` | Table I |
| Handcrafted, reliability weighting: macro F1, mean of 18 noise conditions | 0.639 | `development/specs/summary.csv` (system = ours_reliability_noisy; noise_mean) | description | `specs score` | Table I |
| Handcrafted, reliability weighting: macro F1, worst of 18 noise conditions | 0.609 | `development/specs/summary.csv` (system = ours_reliability_noisy; worst) | description | `specs score` | Table I |
| wav2vec 2.0, early fusion, noise augmentation: macro F1, clean clips | 0.852 | `development/specs/summary.csv` (system = w2v2_early_noisy; clean) | description | `specs score` | Table I |
| wav2vec 2.0, early fusion, noise augmentation: macro F1, mean of 18 noise conditions | 0.780 | `development/specs/summary.csv` (system = w2v2_early_noisy; noise_mean) | description | `specs score` | Table I |
| wav2vec 2.0, early fusion, noise augmentation: macro F1, worst of 18 noise conditions | 0.512 | `development/specs/summary.csv` (system = w2v2_early_noisy; worst) | description | `specs score` | Table I |
| wav2vec 2.0, adaptive gating: macro F1, clean clips | 0.814 | `development/specs/summary.csv` (system = w2v2_adaptive; clean) | description | `specs score` | Table I |
| wav2vec 2.0, adaptive gating: macro F1, mean of 18 noise conditions | 0.734 | `development/specs/summary.csv` (system = w2v2_adaptive; noise_mean) | description | `specs score` | Table I |
| wav2vec 2.0, adaptive gating: macro F1, worst of 18 noise conditions | 0.527 | `development/specs/summary.csv` (system = w2v2_adaptive; worst) | description | `specs score` | Table I |
| wav2vec 2.0, stationary noise in training: macro F1, clean clips | 0.853 | `development/specs_babble/summary.csv` (system = w2v2_early_steady; clean) | description | `babble run` | Table I |
| wav2vec 2.0, stationary noise in training: macro F1, mean of 18 noise conditions | 0.790 | `development/specs_babble/summary.csv` (system = w2v2_early_steady; noise_mean) | description | `babble run` | Table I |
| wav2vec 2.0, stationary noise in training: macro F1, worst of 18 noise conditions | 0.542 | `development/specs_babble/summary.csv` (system = w2v2_early_steady; worst) | description | `babble run` | Table I |
| wav2vec 2.0, background voices in training: macro F1, clean clips | 0.855 | `development/specs_babble/summary.csv` (system = w2v2_early_babble; clean) | description | `babble run` | Table I |
| wav2vec 2.0, background voices in training: macro F1, mean of 18 noise conditions | 0.807 | `development/specs_babble/summary.csv` (system = w2v2_early_babble; noise_mean) | description | `babble run` | Table I |
| wav2vec 2.0, background voices in training: macro F1, worst of 18 noise conditions | 0.630 | `development/specs_babble/summary.csv` (system = w2v2_early_babble; worst) | description | `babble run` | Table I |
| Gain, restaurant at 0 dB, voices against standard training | 0.113 | `development/specs_babble/planned_comparisons.csv` (outcome = restaurant 0 dB, five segments, b = w2v2_early_noisy; mean_diff) | planned test over 18 actors | `babble run` | Table II |
| Holm p, restaurant at 0 dB, voices against standard training | < 0.001 | `development/specs_babble/planned_comparisons.csv` (outcome = restaurant 0 dB, five segments, b = w2v2_early_noisy; p_holm) | planned test over 18 actors | `babble run` | Table II |
| Gain, restaurant at 0 dB, voices against stationary noise | 0.085 | `development/specs_babble/planned_comparisons.csv` (outcome = restaurant 0 dB, five segments, b = w2v2_early_steady; mean_diff) | planned test over 18 actors | `babble run` | Table II |
| Holm p, restaurant at 0 dB, voices against stationary noise | 0.001 | `development/specs_babble/planned_comparisons.csv` (outcome = restaurant 0 dB, five segments, b = w2v2_early_steady; p_holm) | planned test over 18 actors | `babble run` | Table II |
| Gain, mean of 18 noise conditions, voices against standard training | 0.029 | `development/specs_babble/planned_comparisons.csv` (outcome = mean over 18 conditions; mean_diff) | planned test over 18 actors | `babble run` | Table II |
| Holm p, mean of 18 noise conditions, voices against standard training | 0.002 | `development/specs_babble/planned_comparisons.csv` (outcome = mean over 18 conditions; p_holm) | planned test over 18 actors | `babble run` | Table II |
| Twelve cafes at 0 dB, wav2vec 2.0 fusion, standard training: mean macro F1 | 0.691 | `acoustic_environments/specs_cafes/bootstrap.csv` (a = w2v2_early_noisy, b = ''; value) | description, interval over cafes and actors | `cafes run` | Fig. 3, text |
| Twelve cafes at 0 dB, wav2vec 2.0 fusion, stationary noise training: mean macro F1 | 0.710 | `acoustic_environments/specs_cafes/bootstrap.csv` (a = w2v2_early_steady, b = ''; value) | description, interval over cafes and actors | `cafes run` | Fig. 3, text |
| Twelve cafes at 0 dB, wav2vec 2.0 fusion, background voices training: mean macro F1 | 0.747 | `acoustic_environments/specs_cafes/bootstrap.csv` (a = w2v2_early_babble, b = ''; value) | description, interval over cafes and actors | `cafes run` | Fig. 3, text |
| Twelve cafes: gain of voices over standard training | 0.056 | `acoustic_environments/specs_cafes/planned_comparisons.csv` (b = w2v2_early_noisy; mean_diff) | planned test over 12 cafes | `cafes run` | Table II |
| Twelve cafes: cafes with a gain | 12 | `acoustic_environments/specs_cafes/planned_comparisons.csv` (b = w2v2_early_noisy; cafes_better) | planned test over 12 cafes | `cafes run` | Table II |
| Twelve cafes: Holm p | 0.002 | `acoustic_environments/specs_cafes/planned_comparisons.csv` (b = w2v2_early_noisy; p_holm) | planned test over 12 cafes | `cafes run` | Table II |
| Twelve cafes: gain of voices over standard training, low end of the 95 % interval | 0.025 | `acoustic_environments/specs_cafes/bootstrap.csv` (a = w2v2_early_babble, b = w2v2_early_noisy, quantity = mean over twelve cafes; low) | bootstrap over cafes and actors | `cafes run` | text |
| Twelve cafes: gain of voices over standard training, high end of the 95 % interval | 0.093 | `acoustic_environments/specs_cafes/bootstrap.csv` (a = w2v2_early_babble, b = w2v2_early_noisy, quantity = mean over twelve cafes; high) | bootstrap over cafes and actors | `cafes run` | text |
| Held-out actors, handcrafted fusion: gain of noise augmentation in noise | 0.138 | `historical_holdout/comparisons.csv` (clips = noise, b = early_clean; mean_difference) | planned test, once | `sealed (closed)` | text |
| Held-out actors, handcrafted fusion: low end of the 95 % t interval | 0.060 | `historical_holdout/comparisons.csv` (clips = noise, b = early_clean; t_low) | planned test, once | `sealed (closed)` | text |
| Held-out actors, handcrafted fusion: high end of the 95 % t interval | 0.216 | `historical_holdout/comparisons.csv` (clips = noise, b = early_clean; t_high) | planned test, once | `sealed (closed)` | text |
| Held-out actors, handcrafted fusion: actors with a gain | 6 | `historical_holdout/comparisons.csv` (clips = noise, b = early_clean; actors_better) | planned test, once | `sealed (closed)` | text |
| Held-out actors, handcrafted fusion: one-sided p | 0.016 | `historical_holdout/comparisons.csv` (clips = noise, b = early_clean; p_one_sided) | planned test, once | `sealed (closed)` | text |
| Held-out actors, handcrafted fusion: lead over audio on clean clips | 0.243 | `historical_holdout/comparisons.csv` (clips = clean, b = audio; mean_difference) | planned test, once | `sealed (closed)` | text |
| Handcrafted system, every frame: median milliseconds per clip on one core | 1627 | `development/specs/bench.csv` (front_end = ours, cores = 1, stride = 1; p50_ms) | measured | `specs bench` | Table V, Fig. 4 |
| Handcrafted system, every fourth frame: median milliseconds per clip on one core | 743 | `development/specs/bench.csv` (front_end = ours, cores = 1, stride = 4; p50_ms) | measured | `specs bench` | Table V, Fig. 4 |
| wav2vec 2.0 system, every frame: median milliseconds per clip on one core | 2418 | `development/specs/bench.csv` (front_end = w2v2, cores = 1, stride = 1; p50_ms) | measured | `specs bench` | Table V, Fig. 4 |
| wav2vec 2.0 system, every fourth frame: median milliseconds per clip on one core | 1505 | `development/specs/bench.csv` (front_end = w2v2, cores = 1, stride = 4; p50_ms) | measured | `specs bench` | Table V, Fig. 4 |
| Handcrafted system, every fourth frame: peak memory in MB on one core | 475 | `development/specs/bench_memory.csv` (front_end = ours, cores = 1, stride = 4; peak_rss_mb) | measured | `specs memory` | Table V |
| wav2vec 2.0 system, every fourth frame: peak memory in MB on one core | 1562 | `development/specs/bench_memory.csv` (front_end = w2v2, cores = 1, stride = 4; peak_rss_mb) | measured | `specs memory` | Table V |
<!-- table end -->

## Tables and figures of the manuscript

| Item | Generated file | Source files in `results/` |
| --- | --- | --- |
| Table I | `paper_tables/main_results.tex` | `development/specs/summary.csv`, `development/specs_babble/*.csv` |
| Table II | `paper_tables/tests.tex` | `development/pipeline/statistical_comparisons.csv`, `planned_comparisons.csv` of `noise_aware`, `w2v2/main`, `specs`, `specs_babble` and `specs_cafes` |
| Table III | `paper_tables/picture.tex` | `development/specs/summary_blur.csv`, `summary_dark.csv` |
| Table IV | `paper_tables/final_test.tex` | `historical_holdout/scores.csv` |
| Table V | `paper_tables/cost.tex` | `development/specs/bench.csv`, `bench_memory.csv`, `summary.csv` |
| Numbers in the text | `paper_tables/numbers.tex` | all of the above, see `reporting/ieeeconf_paper.py` and `reporting/specs_paper.py` |
| Fig. 1 | `figures/architecture/fig_architecture.pdf` | drawn by code, no data |
| Fig. 2 | `figures/robustness/fig_noise_heatmap.pdf` | `macro_f1_by_condition.csv` of `specs` and `specs_babble` |
| Fig. 3 | `figures/acoustic_environments/fig_cafes.pdf` | `acoustic_environments/specs_cafes/cafes.csv` |
| Fig. 4 | `figures/computational_tradeoffs/fig_tradeoff.pdf` | `development/specs/bench.csv`, `summary.csv`, `specs_cafes/summary.csv` |

## Not claimed

A new method, being first, equality of two systems, live streaming, validity for presentations or felt emotion, wav2vec 2.0 on unseen speakers, or superiority over published systems (none was reproduced).
