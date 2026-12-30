# PresenQ-CPU

When Does Audio-Visual Fusion Pay Off Under Noise? Emotion Recognition on a CPU

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB)
![CPU only](https://img.shields.io/badge/compute-CPU%20only-555555)
![ONNX Runtime 1.32](https://img.shields.io/badge/ONNX%20Runtime-1.32-005CED)
![Multimodal learning](https://img.shields.io/badge/topic-multimodal%20learning-6A5ACD)
![Audio-visual emotion recognition](https://img.shields.io/badge/task-audio--visual%20emotion%20recognition-2F6F73)
![Reproducible from saved predictions](https://img.shields.io/badge/results-recomputable%20from%20saved%20predictions-2E7D32)
![Code licence MIT](https://img.shields.io/badge/code%20licence-MIT-555555)
![Target venue IEEE SPeCS 2027](https://img.shields.io/badge/target%20venue-IEEE%20SPeCS%202027-00629B)

Status: manuscript prepared for submission to the 2027 IEEE International Conference on Signal, Power and Computing Systems (SPeCS 2027), NIT Silchar, track Signal Processing and Computer Vision. It has not been reviewed or accepted.

## Overview

This repository holds the code, protocols, saved predictions and tests of a study on recognizing acted emotion from speech and faces. It compares two kinds of speech features under recorded background noise: 152 handcrafted values and a frozen wav2vec 2.0 network. Everything in the study was computed on a CPU. The two pretrained networks were trained by others, and we do not know on which hardware.

You can recompute every score, test, table and figure of the paper from the files in this repository, without downloading a recording. A full run from the public datasets is possible too and takes hours.

## Motivation

Joining sound and picture helps when both are clean. In noise, a joint model can do worse than the face alone, and an average over noise conditions can hide that. The study asks:

1. When does audio-visual fusion fall below vision alone in noise?
2. How do handcrafted and frozen pretrained speech features behave in the same noise?
3. Does training with noise bring the benefit of fusion back?
4. Do background voices in training help more than stationary noise with the same spectrum?
5. What happens when sound and picture are degraded together?
6. What do accuracy and noise tolerance cost in time and memory on a CPU?

## Contributions

- A controlled comparison of handcrafted and frozen pretrained speech features in 18 recorded noise conditions.
- A comparison of background voices with spectrum-matched stationary noise as training noise, tested in twelve further cafes.
- One evaluation of handcrafted fusion on six held-out actors, with systems and tests fixed beforehand.
- A CPU benchmark of the complete program, from MP4 file to class probabilities.

The study evaluates known classifiers. It introduces no new learning algorithm.

## System architecture

![Sound and picture branches joined by early fusion](figures/architecture/fig_architecture.png)

Each system uses one of the two audio branches. The visual branch reads face landmarks with a frozen network and summarizes them over the clip. The dashed box is active in training only. Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Datasets

| Dataset | Role | Licence |
| --- | --- | --- |
| RAVDESS speech videos | 1,440 clips of 24 actors, eight portrayed emotions | CC BY-NC-SA 4.0 |
| DEMAND | recorded noise, two places for training and six for testing | CC BY 4.0 |
| Speech Commands, test set v0.02 | source of the background voices for training | CC BY 4.0 |
| TUT Acoustic Scenes 2016 | twelve cafes and restaurants, testing only | non-commercial research |

No recording is included. Sources, checksums and terms are in [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

## Methodology

Development results come from nested cross-validation over 18 actors, with six outer and five inner folds. No actor is in both training and test data of a fold. The main measure is macro F1, on clean clips, as the mean over 18 noise conditions (six places at 20, 10 and 0 dB) and in the worst condition. Planned comparisons use exact paired sign-flip tests with Holm correction. The frozen protocols are in [docs/EXPERIMENTAL_PROTOCOL.md](docs/EXPERIMENTAL_PROTOCOL.md).

## Main results

Development stage, 18 actors, actor-disjoint cross-validation. Bold marks the best value of a column among these systems.

| System | Clean | Mean in noise | Worst condition |
| --- | --- | --- | --- |
| Visual only | 0.612 | 0.612 | 0.612 |
| Handcrafted, early fusion, noise augmentation | 0.681 | 0.660 | **0.644** |
| Handcrafted, reliability weighting | 0.671 | 0.639 | 0.609 |
| wav2vec 2.0, early fusion, noise augmentation | 0.852 | 0.780 | 0.512 |
| wav2vec 2.0, adaptive gating | 0.814 | 0.734 | 0.527 |
| wav2vec 2.0, with stationary noise | 0.853 | 0.790 | 0.542 |
| wav2vec 2.0, with background voices | **0.855** | **0.807** | 0.630 |

No system is best everywhere. wav2vec 2.0 leads on clean clips and on average. In the worst condition, a restaurant at 0 dB, the handcrafted system scores higher, and wav2vec 2.0 with standard augmentation falls below vision.

Twelve further cafes at 0 dB, wav2vec 2.0 fusion:

| Training noise | Mean macro F1 | 95 % interval |
| --- | --- | --- |
| Standard | 0.691 | 0.623 to 0.753 |
| Plus stationary noise | 0.710 | 0.647 to 0.766 |
| Plus background voices | 0.747 | 0.696 to 0.795 |

Voices gain 0.056 over standard augmentation (95 % interval 0.025 to 0.093, better in 12 of 12 cafes, exact test over cafes, Holm-corrected p = 0.002). The cafes are new and the speakers are not: these are the same 18 actors.

Held-out actors: on 2026-12-28 the handcrafted systems were scored once on six unseen actors. Noise augmentation gained 0.138 in macro F1 in noise (95 % t interval 0.060 to 0.216, 6 of 6 actors, one-sided p = 0.016). No wav2vec 2.0 system has been tested on unseen actors. These six actors are used up as a confirmatory test set and must not be scored again.

Each number is linked to its file and program in [docs/CLAIM_EVIDENCE_MAP.md](docs/CLAIM_EVIDENCE_MAP.md).

## CPU computational efficiency

Complete program on one core, median time per clip (18 clips of 3.7 s on average, three repeats):

| System | Video frames used | Time per clip | Peak memory |
| --- | --- | --- | --- |
| Handcrafted | all | 1,627 ms | 474 MB |
| Handcrafted | every fourth | 743 ms | 475 MB |
| wav2vec 2.0 | all | 2,418 ms | 1,564 MB |
| wav2vec 2.0 | every fourth | 1,505 ms | 1,562 MB |

Measured on a shared virtual machine (Intel Xeon, 2.10 GHz). The programs process finished files. Live streaming was not built or tested. See [benchmarks/README.md](benchmarks/README.md).

## Installation

Python 3.13 is required, because the pinned librosa 1.1.0 does not support older versions. The project was tested on Linux only. MediaPipe needs two system libraries even for CPU work (Debian and Ubuntu: `sudo apt install libegl1 libgles2`).

```bash
git clone https://github.com/mazumdarsoumya/PresenQ-CPU.git
cd PresenQ-CPU
```

The address above is the planned one. Use the real address once the repository exists.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -e .
```

On Windows, with PowerShell (not tested, and the timing programs need Linux):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Check the result:

```bash
presenq doctor
```

## Quick start

This recomputes the scores, tests, tables, figures and claims from saved predictions. It needs no recording and takes a few seconds.

```bash
presenq reproduce
```

[notebooks/PresenQ_CPU_Quickstart.ipynb](notebooks/PresenQ_CPU_Quickstart.ipynb) shows the same with explanations.

## Full reproduction

```bash
presenq prepare-data all
presenq extract-features
presenq train
presenq evaluate
```

The download is about 12 GB plus the cafe recordings, and the feature step took several hours on four cores. Read the licences first. Add `--dry-run` to see which programs a command starts. [REPRODUCIBILITY.md](REPRODUCIBILITY.md) has four levels, from a short check to a full run, and says what was measured.

## Repository structure

```text
src/presenq_cpu/     audio, vision, augmentation, fusion, classifiers, evaluation, statistics,
                     experiments (the programs of the study), reporting, benchmarking, command line
configs/             frozen settings, sources with checksums, CPU settings
data/                actor split, clip manifest (no recordings)
experiments/         one page per experiment: question, data, commands, result files
results/             saved predictions, scores, tests, tables, claims
figures/             the four figures
benchmarks/          time and memory
scripts/             independent recomputation of scores and tests
tests/               unit, integration, regression and scientific tests
notebooks/           quickstart, Kaggle, Colab
paper/SPeCS2027/     what the manuscript uses, and why it is not here
docs/                cards, protocols, statistics, limits, ethics
```

## Limitations

RAVDESS is acted, in a studio, with two sentences. The 18 development actors were used many times. The worst condition rests on one recording. Noise was added by computer. wav2vec 2.0 has no test on unseen actors. Timings come from one shared machine. This is no presentation-quality, clinical or psychological assessment tool, and its outputs do not show what a person feels. More in [docs/LIMITATIONS.md](docs/LIMITATIONS.md) and [docs/RESEARCH_ETHICS.md](docs/RESEARCH_ETHICS.md).

## Licensing

The project's own code is under the [MIT licence](LICENSE). That licence does not cover the datasets, the two pretrained networks or the Python packages, which keep their own terms. The wav2vec 2.0 model and RAVDESS are for non-commercial use. See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md).

## Citation

Citation data is in [CITATION.cff](CITATION.cff). Until the manuscript is published, please cite the repository:

```bibtex
@software{mazumdar_presenq_cpu,
  author  = {Mazumdar, Soumya},
  title   = {{PresenQ-CPU}: audio-visual emotion recognition under noise on a {CPU}},
  version = {1.0.0},
  year    = {2026}
}
```

## Research disclosures

Claude (Anthropic), a large language model, wrote the analysis and figure code and drafted the text of the manuscript and of this documentation under the direction of the author, who is responsible for the content. Analysis plans were committed to version control before the runs they describe, without external registration. The project reports no external funding.

## Author and contact

Soumya Mazumdar, Department of Computer Science and Business Systems, Gargi Memorial Institute of Technology, Kolkata, West Bengal, India. ORCID [0009-0006-3521-9557](https://orcid.org/0009-0006-3521-9557). Please use the issue tracker for questions about the code.

## Acknowledgments

The study rests on public work: RAVDESS (Livingstone and Russo), DEMAND (Thiemann, Ito and Vincent), Speech Commands (Warden), TUT Acoustic Scenes 2016 (Mesaros, Heittola and Virtanen), the wav2vec 2.0 model of Wagner et al., MediaPipe, ONNX Runtime, librosa and scikit-learn.
