# Release checklist

## Done in preparation

- [x] Installs in a new Python 3.13 environment
- [x] Tests, tables, figures, numbers and claims pass from saved results
- [x] Results equal the files of the research repository byte for byte
- [x] No recordings, model weights, fitted classifiers or keys in the release
- [x] Notebooks and workflow are CPU only

## Decisions of the author before anything becomes public

- [x] MIT licence for the code: the author confirmed the rights on 2026-12-30
- [ ] Licence for saved predictions, figures and documents
- [ ] SPeCS 2027 organizers: is review anonymous, and may code be public before the decision?
- [ ] IEEE policy on preprints, before the manuscript is added
- [ ] Name, affiliation and ORCID in `README.md` and `CITATION.cff`
- [ ] Licence of the MediaPipe model file and the terms of TUT Acoustic Scenes 2016
- [ ] Whether the institution asks for an ethics review of secondary data use

## When publication is approved

- [ ] Create the repository from this folder with a new git history. The history of the research repository is not meant for publication, see [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md)
- [ ] Replace the planned address in `README.md` if the real one differs, and in the notebooks
- [ ] See the workflow pass on GitHub, then add its badge
- [ ] Run the Kaggle and Colab notebooks once and note the date
- [ ] Add `repository-code` and `date-released` to `CITATION.cff`
- [ ] Set the topics
- [ ] Tag `v1.0.0` and use [RELEASE_NOTES_v1.0.0.md](RELEASE_NOTES_v1.0.0.md)
- [ ] Add a DOI only after an archive such as Zenodo has issued one

## Recommended topics

audio-visual-emotion-recognition, multimodal-learning, emotion-recognition, affective-computing, signal-processing, computer-vision, speech-processing, wav2vec2, mediapipe, noise-robustness, multimodal-fusion, cpu-only, onnx-runtime, reproducible-research, machine-learning, research-software
