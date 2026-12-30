# Datasets

No recording is in this repository, and none may be added. `configs/datasets/sources.json` holds the addresses and checksums used by `presenq prepare-data`. Licences were read on the Zenodo records or in the publications in December 2026. Check them again before use.

## RAVDESS

- Source: Zenodo record [1188976](https://zenodo.org/records/1188976), version 1.0.0.
- Citation: S. R. Livingstone and F. A. Russo, "The Ryerson audio-visual database of emotional speech and song (RAVDESS)," PLOS ONE 13(5), e0196391, 2018, doi 10.1371/journal.pone.0196391.
- Licence: CC BY-NC-SA 4.0. Non-commercial use, attribution, share alike.
- Files used: `Video_Speech_Actor_NN.zip`, one per actor, audio-video files `01-01-*.mp4`, 60 per actor. Eight portrayed emotions, two sentences, professional actors.
- Early pilot runs also used `Audio_Speech_Actors_01-24.zip` and the OpenFace tracking files of Zenodo record 3255102.
- Integrity: MD5 per archive in `configs/experiments/pipeline.json` (18 development actors) and `configs/experiments/sealed.json` (six held-out actors). Size and CRC32 per video in `data/manifests/ravdess_video_crc.json`.
- Role: 18 actors (1,080 clips) for development, six actors (360 clips) for one final test. The split is in `data/splits/actor_split.json`.
- Redistribution: this repository contains file names, labels taken from the file names, predictions and scores. It contains no recording and no feature file.

## DEMAND

- Source: Zenodo record [1227121](https://zenodo.org/records/1227121), version 1.0, 16 kHz archives, channel 1.
- Citation: J. Thiemann, N. Ito and E. Vincent, "The diverse environments multi-channel acoustic noise database (DEMAND)," Proceedings of Meetings on Acoustics, 035081, 2013, doi 10.1121/1.4799597.
- Licence: CC BY 4.0.
- Integrity: MD5 in `configs/experiments/noise_aware.json` and `noise_combined.json`.
- Role: `DKITCHEN` and `OHALLWAY` for training. `OMEETING`, `PCAFETER`, `OOFFICE`, `DLIVING`, `PRESTO` and `PSTATION` for testing only. Each place is one recording of five minutes.
- Preprocessing: a random stretch per clip, mean removed, scaled to the wanted signal-to-noise ratio over the whole clip.

## Speech Commands

- Source: [test set v0.02](https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_test_set_v0.02.tar.gz), 113 MB.
- Citation: P. Warden, "Speech Commands: a dataset for limited-vocabulary speech recognition," arXiv:1804.03209, 2018.
- Licence: CC BY 4.0.
- Integrity: SHA-256 in `experiments/babble.py`.
- Role: words of 239 speakers become 300 s of background voices (eight parallel streams). Training only.

## TUT Acoustic Scenes 2016, development set

- Source: Zenodo record [45739](https://zenodo.org/records/45739).
- Citation: A. Mesaros, T. Heittola and T. Virtanen, "TUT database for acoustic scene classification and sound event detection," EUSIPCO, pp. 1128-1132, 2016.
- Licence: a licence of its authors for non-commercial scientific use. Read the terms in the record before use.
- Files used: the 78 recordings labelled cafe/restaurant, from twelve places. `presenq prepare-data cafes` reads them by byte range out of the eight archives and checks the CRC of each.
- Integrity: SHA-256 of all 78 files in `results/acoustic_environments/specs_cafes/manifest_cafes.json`.
- Preprocessing: channels averaged, segments joined in order of time, resampled from 44.1 to 16 kHz.
- Role: testing only. Nothing was trained or tuned on it.

## Folders after `presenq prepare-data all` and `presenq extract-features`

```text
data/local/models/           face_landmarker.task, wav2vec2.onnx
data/local/ravdess/          archives, videos, sound, cache
data/local/demand/           eight archives
data/local/speech_commands/  one archive
data/local/cafes/            78 WAV files
data/local/work/             features and fitted models
```
