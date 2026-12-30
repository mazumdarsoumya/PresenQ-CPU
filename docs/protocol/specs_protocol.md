# Experimental protocol cpu-v1-specs-1

Written and committed on 2026-12-29 before any score, timing or feature described here was computed. It covers only the experiments added for the SPeCS 2027 paper. The historical protocol and its amendments 1 to 10 stay unchanged in `research/experimental_protocol.md`. The plan of the single final test stays in `research/SEALED_TEST_PLAN.md`.

What was already known when this was written: every result of amendments 1 to 10 and of the final test, among them that fusion with wav2vec 2.0 and noisy training scores 0.512 in restaurant noise at 0 dB. All experiments below are therefore exploratory. Nothing here is a first look at the development actors.

Rules that hold throughout. CPU only. The 18 development actors, the same folds, seed, noisy training copies, classifier, grid for C and inner validation as in amendments 7 to 10. The six historical test actors (2, 7, 13, 14, 18, 21) are not opened, trained on or scored. All results are reported, whichever way they go.

## A. Complete program from MP4 file to prediction, both audio front ends

One process does everything: open the file, decode the sound, compute audio features (152 of ours, or 1,024 from wav2vec 2.0), decode the video, run the face model, compute 342 visual features, scale and classify with the noisy-trained early fusion model.

- 18 benchmark clips, one per development actor, chosen earlier by a fixed rule. The same clips for every configuration.
- Factors: front end (2), cores (1, 4, by process affinity), video frames (all, every 2nd, every 4th). 12 configurations.
- Three repeats of every configuration, each in a fresh process, in an order shuffled within each repeat (seed 20261229). Two warm-up clips are not counted.
- Reported: mean, median and 95th percentile per clip over all repeats, real-time factor, range of the median over repeats, component times, peak resident memory of the complete process, cold start (process creation to first prediction), sustained throughput (seconds of video per second), model sizes.
- Nothing else runs during the timing. Features computed in the timing run must equal the stored ones, otherwise the timing is void.

## B. Probabilities, calibration and simple ways to weight the modalities

The systems of amendment 10 are refitted with the main grid. Their scores must reproduce the stored ones. New: class probabilities are kept, giving expected calibration error (10 bins), negative log-likelihood and Brier score on clean clips and in noise. No calibration is fitted.

New fusion rules, both front ends, noisy training, weights fitted on inner validation predictions of training actors only:
- select: the modality with the higher maximum probability decides.
- quality gate: the gate of amendment 7 (level contrast of the sound), now also with wav2vec 2.0.
- adaptive gate: a logistic function of level contrast, maximum audio probability and maximum visual probability sets the audio weight.

Two comparisons are fixed in advance, two-sided exact sign-flip test on per-actor macro F1 averaged over the 18 noise conditions, Holm over the two: adaptive gate against early fusion, once per front end. An adaptive rule is recommended only if it wins its comparison.

## C. Condition by condition, and the restaurant at 0 dB

- The full matrix of six places by three levels from stored predictions: macro F1, difference to clean, difference to vision, mean, median, worst.
- Bootstrap intervals over actors for the difference between the two front ends in the restaurant at 0 dB, and for the worst-condition score, with the worst condition chosen anew in every resample. No test.
- New noise segments from the existing recordings at 0 dB: four for the restaurant, one for each other place. They are segments of the same recording, so they are no new environments.
- A stationary noise with the long-term spectrum of the restaurant recording and random phase, at 0 dB. If fusion with wav2vec 2.0 does better there than in the restaurant, the spectrum alone does not account for the loss.
- Description of each recording: share of power between 300 and 3,400 Hz, spectral centroid, level variation, modulation between 2 and 8 Hz.
- Drift: distance between the features of a noisy clip and of its clean original, in units of the training standard deviation, by condition, for both front ends.
- Prediction shares, confusions and per-actor scores in that condition.
No cause will be claimed that these data do not show.

## D. Silence trimming

Our features are computed on trimmed clips and wav2vec 2.0 hears whole clips. Our features are recomputed without trimming for all training copies and test conditions, and audio and early fusion are refitted. This separates the trimming from the choice of features on our side only.

## E. Sound and picture degraded together

Models as trained, visual features from clean video. At test time the video of all 1,080 clips is degraded in one of two ways and tracked again with the same face model:
- blur: Gaussian, standard deviation 8 pixels at 640 pixels width;
- dark: brightness times 0.1, then Gaussian sensor noise with standard deviation 5 of 255.
A clip with fewer than three detected faces gets the training mean as visual features and visual quality 0. Scored: vision, early fusion with clean and noisy training, reliability fusion and the adaptive gate, for both front ends, on clean sound and in the 18 noise conditions. Description with bootstrap intervals, no tests.

## F. Frame sampling

Visual features from every 2nd frame are extracted and those from every 4th frame reused. Early fusion with noisy training is refitted for both front ends. This gives the accuracy that belongs to each timing in part A.

## G. Background talkers in training (added 2026-12-29, after parts A to F)

Written after the results of parts A to F were known and before any score of this part. The question comes from those results: wav2vec 2.0 fusion does worst in the restaurant at 0 dB, a place full of voices, and no training noise held voices.

Noise: words of the Speech Commands test set v0.02 (Warden 2018, CC BY 4.0), a corpus that is not used anywhere else here. Eight streams of words run in parallel, each going from speaker to speaker, trimmed and at equal level, for 300 s (seed 20261230). Every training clip gets three more copies with a random stretch of this recording at 25, 15 and 5 dB. A control gets three copies at the same levels with stationary noise of the same long-term spectrum. Both train on seven copies per clip, so they differ only in whether the added noise is made of voices. The former noisy training has four copies.

Features, folds, classifier, search grid and test conditions stay the same. Test recordings are not used in training. Models: audio and early fusion for both front ends. The former systems are not refitted, their stored labels are used.

Planned comparisons, one Holm family of three, exact two-sided sign-flip tests on macro F1 per actor, wav2vec 2.0 early fusion:

1. babble against former noisy training, restaurant at 0 dB, mean over five segments
2. babble against steady control, same outcome
3. babble against former noisy training, mean over the 18 conditions

Comparison 1 tells whether voices in training help in the worst place, comparison 2 whether it is because they are voices. Babble training is recommended for wav2vec 2.0 only if comparison 1 is positive with corrected p < 0.05 and comparison 3 is not negative with corrected p < 0.05. All else, and everything for the handcrafted features, is description with bootstrap intervals. The result is reported whichever way it goes. The same 18 actors and the same restaurant recording raised the question, so this is no independent confirmation.

## H. New cafes, frame sampling and degraded video with voices in training (added 2026-12-29, after part G)

Written after the results of part G and an outside review of the paper, before any score of this part. No recording of the new noise set had been heard or analysed. Only its file list, licence and description had been read.

H1, frame sampling. wav2vec 2.0 early fusion with voices in training is refitted with every 2nd and every 4th video frame. Clean, mean over 18 conditions and worst condition are reported. The paper recommends every 4th frame for this system only if clean and mean stay within 0.02 of all frames. That is a rule for the wording and no test of equality.

H2, degraded video. The models of part G score blurred and dark test video. Description with bootstrap intervals, together with intervals for the stored adaptive gate against early fusion and against audio alone.

H3, new noise places. TUT Acoustic Scenes 2016 (Zenodo 45739 and 165995, free for non-commercial research) holds twelve recordings labelled cafe/restaurant, each from a different place: a052, a053, a060, a082, a083, a106, a107, a109, a126, a130, b050, b056. All twelve are used and none is left out afterwards. Channels are averaged, segments joined in order of time, sound resampled to 16 kHz. Every development clip is mixed with every cafe at 0 dB, random stretch, seed 20261231. No model is trained or tuned on them.

Planned comparisons, one Holm family of four, exact two-sided sign-flip tests. The unit is the cafe (n = 12) and the outcome is macro F1 pooled over the 1,080 clips:

1. voices in training against the first recipe
2. voices against steady noise of the same spectrum
3. voices against vision alone
4. wav2vec 2.0 with voices against handcrafted fusion with the first recipe

Intervals resample cafes and actors together. Spearman's correlation between the share of noise power from 300 to 3,400 Hz and the score of wav2vec 2.0 fusion with the first recipe is reported as a description. It checks the ranking found on six recordings. The places are new, the actors are the 18 development actors, so nothing here concerns new speakers. All results are reported whichever way they go.

## Not done, and why

- No new audio-visual data set. The candidates need an application or a licence decision by the researcher, and the deadline is in January 2027.
- No smaller pretrained speech model and no fine-tuning. Reducing the 1,024 values after extraction would not shorten the extraction.
- No second use of the six historical test actors.

## Log of deviations

- 2026-12-29, part A. The timing run was made as planned. Its memory column was wrong: Linux hands the peak memory of a parent process to its child in `ru_maxrss`, so every run with our features showed 1,273 MB. The column was removed and peak memory was measured again in separate runs of the same twelve configurations, one repeat each, with `VmHWM`. No timing was repeated or replaced.
- The program and its features were tested on single clips before the protocol was committed. No score or timing was kept from these tests.
- 2026-12-29, part G. The first start of the feature run was stopped after two minutes, before any feature or score, because reading the compressed archive in sorted order was slow. The reading order changed, the order of the words did not.
- 2026-12-29, part H. All twelve cafes are in the development archive (Zenodo 45739, 78 files). The evaluation archive (165995) names its files without the place, so it holds none of the listed identifiers and is not used. The first fetch failed for a missing method and was repeated. No score existed at that time.
