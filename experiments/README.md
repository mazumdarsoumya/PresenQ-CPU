# Experiments

One page per question. The programs are in `src/presenq_cpu/experiments`, because several questions share one program and its features. `--dry-run` shows the programs behind a command. The commands need the data of level 3 in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md), except for the held-out test.

| Page | Question |
| --- | --- |
| [Clean recognition](clean_recognition/README.md) | Do sound and picture together beat each alone on clean clips? |
| [Acoustic noise](acoustic_noise/README.md) | When does fusion fall below vision? |
| [Noise augmentation](noise_augmentation/README.md) | Does training with noise bring the benefit of fusion back? |
| [Background voices](background_voices/README.md) | Do voices in training help where the noise is full of voices? |
| [Spectrum-matched stationary noise](spectrum_matched_noise/README.md) | Is it the voices that help, or their spectrum? |
| [Twelve further cafes](independent_cafes/README.md) | Does the gain from voices hold in places that no system had seen? |
| [Degraded video](visual_degradation/README.md) | What happens when sound and picture are both poor? |
| [Feature ablation](feature_ablation/README.md) | What do single choices contribute? |
| [Held-out test](historical_holdout/README.md) | Does the gain from noisy training hold for unseen actors? |
| [Fewer video frames](frame_subsampling/README.md) | How much accuracy does it cost to skip frames? |
