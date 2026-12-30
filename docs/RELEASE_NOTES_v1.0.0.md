# PresenQ-CPU 1.0.0, draft of the release notes

Not released. The author decides on the date.

Code, protocols, saved predictions and tests for the manuscript "When Does Audio-Visual Fusion Pay Off Under Noise? Emotion Recognition on a CPU", prepared for submission to IEEE SPeCS 2027.

What you can do with it:

- Recompute all scores, tests, tables and figures in a few seconds with `presenq reproduce`, without downloading a recording.
- Repeat the study from public datasets with `presenq prepare-data`, `extract-features`, `train` and `evaluate`.

What to know:

- Python 3.13, tested on Linux only.
- Datasets and pretrained models are not included. RAVDESS, the wav2vec 2.0 model and TUT Acoustic Scenes are for non-commercial use.
- wav2vec 2.0 results come from development actors only. The six held-out actors were used once and stay closed.
