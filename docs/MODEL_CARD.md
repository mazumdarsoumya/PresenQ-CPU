# Models

Two published networks are used frozen. Neither is in this repository, and the MIT licence of the code does not cover them.

## wav2vec 2.0 for dimensional speech emotion

| Item | Value |
| --- | --- |
| Model | `w2v2-L-robust-12.6bc4a7fd`, version 1.1.0, 12 transformer layers |
| Authors | J. Wagner et al., "Dawn of the transformer era in speech emotion recognition," IEEE TPAMI 45(9), 2023, doi 10.1109/TPAMI.2023.3263585 |
| Source | Zenodo record [6221127](https://zenodo.org/records/6221127) |
| Licence | CC BY-NC-SA 4.0 |
| MD5 of the archive | `76fef8c090addd7fcee60c64e9536ced` |
| SHA-256 of `model.onnx` | `9b6e449686c0db86f5c607b8c9fa1d87468c27198a1f0a20280c4e258239763d` |
| Size | 661 MB unpacked |
| Input | `signal`, float32, 1 x samples, 16 kHz mono |
| Outputs | `hidden_states`, float32, 1 x 1,024 (used). `logits`, float32, 1 x 3, arousal, dominance and valence (not used) |
| Precision | float32, not quantized |
| Runtime | ONNX Runtime 1.32.0, `CPUExecutionProvider`, thread count set by the program |

Its authors fine-tuned it on MSP-Podcast. We did not change its weights. We do not know on which hardware it was trained.

## MediaPipe face landmarker

| Item | Value |
| --- | --- |
| Model | face landmarker, float16 task file, version 1 |
| Source | [Google's model storage](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) |
| Licence | Apache 2.0 according to its publisher. The author has not yet confirmed this for the model file itself |
| SHA-256 | `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff` |
| Size | 3.8 MB |
| Input | RGB frames, 640 pixels wide, video mode |
| Outputs | 52 blendshape scores (51 used) and a 4 x 4 face transform |
| Runtime | MediaPipe 1.5.0, CPU delegate |

## The classifiers of the study

Logistic regression on standardized features, eight classes, penalty chosen from 0.0001 to 0.1 by inner validation. They are small (54 KB with handcrafted features, 129 KB with wav2vec 2.0).

Fitted classifiers are not distributed. They were fitted on features of RAVDESS, which is for non-commercial use, and pickle files run code when loaded. The checksum, penalties and package versions of the held-out test's classifiers are in `results/historical_holdout/models.json`.

Intended use: research on audio-visual fusion in noise. Not intended: judging real people. Scores by emotion and typical confusions are in `results/development/error_analysis`.
