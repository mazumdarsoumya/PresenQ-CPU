# Third-party licences

The MIT licence in `LICENSE` covers the original code of this project. It covers nothing in the tables below. None of these items is stored in this repository. Users obtain them from their sources and accept their terms.

## Datasets

| Item | Licence | Consequence |
| --- | --- | --- |
| RAVDESS | CC BY-NC-SA 4.0 | non-commercial use, attribution, derived recordings under the same licence |
| DEMAND | CC BY 4.0 | attribution |
| Speech Commands v0.02 | CC BY 4.0 | attribution |
| TUT Acoustic Scenes 2016 | terms of its authors, non-commercial scientific use | read the terms in the record |
| OpenFace tracks for RAVDESS (pilot only, Zenodo 3255102) | see the record | not needed for the paper |

## Pretrained models

| Item | Licence |
| --- | --- |
| wav2vec 2.0 model of Wagner et al., version 1.1.0 | CC BY-NC-SA 4.0 |
| MediaPipe face landmarker | Apache 2.0 according to its publisher, still to be confirmed by the author for the model file |

Anyone who wants to use the complete system commercially needs other terms for RAVDESS, the wav2vec 2.0 model and the TUT recordings. The MIT licence of the code does not provide them.

## Python packages

Read from the metadata of the installed versions.

| Package | Version | Licence |
| --- | --- | --- |
| numpy | 2.5.5 | BSD-3-Clause, with parts under 0BSD, MIT, Zlib and CC0-1.0 |
| scipy | 1.18.1 | BSD |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| librosa | 1.1.0 | ISC |
| soundfile | 0.14.0 | BSD-3-Clause |
| psutil | 7.2.2 | BSD-3-Clause |
| matplotlib | 3.11.2 | Matplotlib licence, based on the Python Software Foundation licence |
| mediapipe | 1.5.0 | Apache 2.0 |
| opencv-python-headless | 5.1.0.95 | Apache 2.0 |
| av | 19.1.0 | BSD-3-Clause |
| onnxruntime | 1.32.0 | MIT |
| opensmile (optional, pilot only) | see `pyproject.toml` | research licence of audEERING, no commercial use without agreement |
| pytest, ruff (development) | 9.2.0, 0.17.8 | MIT |
| nbclient, nbformat, ipykernel (development) | 0.11.0, 5.11.1, 7.4.0 | BSD-3-Clause |

Binary wheels can contain further libraries, for example FFmpeg in `av` and `opencv-python-headless`, and libsndfile in `soundfile`. Their terms are in the wheels.

## Results and documents

Saved predictions, scores, figures and documents were made in this project. Predictions name RAVDESS clips by their file names. Which licence applies to these files is the author's decision and still open. The IEEE and conference template files are not included.
