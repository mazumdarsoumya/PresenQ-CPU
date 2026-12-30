# Architecture

![Sound and picture branches](../figures/architecture/fig_architecture.png)

## From a clip to a prediction

| Stage | What happens | Code |
| --- | --- | --- |
| Sound track | decoded with PyAV, mixed to mono, resampled to 16 kHz | `audio/decoding.py` |
| Handcrafted branch, 152 values | silence cut at 35 dB below the loudest frame. 20 MFCC, spectral centroid, roll-off, flatness, energy and YIN pitch, six statistics each, plus duration and pause ratio | `audio/handcrafted.py` |
| wav2vec 2.0 branch, 1,024 values | the frozen network reads the whole clip, and the mean of its last layer over time is kept | `audio/wav2vec.py` |
| Visual branch, 342 values | frames at 640 pixels width, MediaPipe face landmarker, 51 expression scores and 6 head-pose values, six statistics each | `vision/landmarks.py`, `vision/functionals.py` |
| Classifier | standardized features, multinomial logistic regression, eight classes | `classifiers/linear.py` |

A system uses one audio branch, never both. Early fusion joins the audio and visual vectors (494 or 1,366 values) before the classifier.

## Other fusion rules that were compared

- Mean late fusion averages the class probabilities of an audio and a visual classifier.
- Reliability weighting weights them by the inner log loss, and the visual side also by the share of frames with a face.
- Adaptive gating computes the audio weight per clip from the level contrast of the sound and both maximum probabilities (`fusion/gates.py`). It lost its two planned comparisons with early fusion and was not adopted.

## Training noise

Standard augmentation adds three noisy copies of each training clip (white noise, kitchen and hallway of DEMAND, at 25, 15 and 5 dB). Two variants add three more copies: eight streams of single spoken words (`augmentation/voices.py`), or stationary noise with the same long-term spectrum (`spectrum_noise` in `augmentation/noise.py`).

## Package layout

The library packages hold the functions named above. `experiments/` holds one program per part of the protocol, and each shows its commands at the top. `reporting/` turns saved results into tables, figures and claims. `workflow.py` knows the order of the programs, and `cli.py` is the `presenq` command.

The functions were moved from the research code as text. A comparison of syntax trees shows no change except in two reporting functions and in the entry point of the held-out test, which now refuses to score.

## CPU settings

ONNX Runtime sessions get `CPUExecutionProvider` and a chosen number of threads. MediaPipe gets the CPU delegate. Numeric libraries use one thread per process by default, because the programs start several processes (`configs/cpu/default.json`). `--threads` of the `presenq` command changes that. The timing programs bind each process to one or four cores.
