# CPU V1.0 pilot protocol (cpu-v1-pilot-1)

Status: written and committed before any model was fitted. PROPOSED; the final protocol needs the researcher's approval.

## Scope

Task: eight-class acted emotion on RAVDESS speech. This is a proxy task. It tests whether the CPU audio-visual pipeline extracts and fuses information, and what it costs. It says nothing about presentation quality, because RAVDESS has no such labels (two scripted sentences spoken by 24 actors).

## Data

Original Zenodo records, checked against the published MD5: 1188976 (speech audio, 1,440 WAV files) and 3255102 (OpenFace 2.1.0 tracking of the audio-video clips). Audio clip 03-x and tracking file 01-x with the same remaining codes are the same performance. Both records are CC BY-NC-SA 4.0.

## Splits

Unit: actor. Six actors (three male, three female) are drawn with seed 20261215 as the held-out test set. They are excluded from every step of the pilot: no feature statistic, no model and no score uses them. The remaining 18 actors form the development set, evaluated with 6-fold cross-validation grouped by actor. Hyperparameters are chosen inside each training fold with 5-fold grouped cross-validation. Scaling is fitted on training folds only.

The held-out actors stay sealed until the researcher approves the final protocol. They are then scored once.

## Systems, fixed in advance

1. Majority class.
2. Audio only: functionals of MFCC, energy, pitch and spectral shape, with logistic regression and with an RBF SVM.
3. Visual only: functionals of OpenFace action units, head pose and gaze, same two classifiers.
4. Early fusion: concatenated features, same two classifiers.
5. Late fusion: unweighted mean of the audio and visual logistic-regression probabilities.
6. Reliability-weighted late fusion: weights from each modality's inner cross-validation log loss, with the visual weight also multiplied by the clip's tracking confidence.

Ablations on the early-fusion logistic regression: remove MFCC, prosody (pitch and energy), action units, pose, gaze, temporal functionals.

Missing-modality test: late fusion falls back to the available modality; early fusion receives the training mean.

## Metrics

Primary: macro F1 on pooled out-of-fold predictions. Also accuracy, balanced accuracy, Matthews correlation, per-class F1, log loss, multiclass Brier score and expected calibration error. Intervals: 95 % percentile bootstrap over actors, 2,000 resamples. Comparisons: exact paired sign-flip permutation test on per-actor macro F1 (2^18 assignments), Holm correction over these planned comparisons: early fusion vs audio, early fusion vs visual, late vs early, reliability-weighted vs late (all logistic regression).

## CPU cost

Measured on the machine named in the results file: audio feature extraction and prediction latency per clip, real-time factor, peak resident memory, model size, at 1, 2 and 4 threads. The OpenFace features are precomputed by the dataset authors, so their extraction cost is unknown here and must not be left out silently. The cost of a replacement visual front end is measured separately on one actor's video.

## Limits known in advance

A cross-validated development result is not a test result. The machine is a development container, not Kaggle. Acted emotion does not transfer to presentation skill without evidence.

## Amendment 1 (before any fit)

The regularisation grids are now stated per classifier in `configs/cpu_v1/pilot.json`: logistic regression 0.0001 to 0.1 (hundreds of correlated standardised features need stronger regularisation than the first shared grid allowed) and SVM 0.1 to 100. No RAVDESS model had been fitted when this was changed.

## Amendment 2 (before any fit)

The released tracking files have no `success` column. A frame counts as valid when its tracking confidence is at least 0.8. Features had not been computed for any clip when this was set.

## Amendment 3 (after the first results were seen, therefore exploratory)

Two additions requested by the directive that the original protocol lacked. (a) The main systems are repeated with two more fold assignments (fold seeds 1 and 2) to show how much the scores move with the split. (b) A published feature set, eGeMAPSv02 functionals (Eyben et al., 2016) from the openSMILE Python package, replaces the project's audio features with the same classifiers, folds and grids. The held-out actors stay sealed. Neither addition changes the planned comparisons or their correction.

## Amendment 4 (exploratory, written before these runs)

(a) Audio noise: models are trained on clean clips and scored on held-out folds whose audio has white Gaussian noise added at 20, 10 and 0 dB signal-to-noise ratio (noise seed 20261215 plus the clip index). This addresses hypothesis H5: reliability weighting should lose less macro F1 than the unweighted mean. The reliability weight uses clean inner-fold log loss and visual tracking confidence, so it has no direct measure of audio noise. (b) Frame rate: action units, pose and gaze are taken from every 2nd or 4th video frame, in training and scoring alike. White noise is a simple degradation and does not represent room noise or competing speech. Same folds as the main run. The held-out actors stay sealed.

## Amendment 5: one end-to-end pipeline (cpu-v1-pipeline-1), written before any fit on these features

Reason. The pilot measured accuracy with OpenFace files made by the dataset's authors and speed with a different visual model. An external review named this as the main technical weakness. This analysis uses one program for training, scoring and timing.

Input and program. One RAVDESS audio-video MP4 (modality 01, speech). Sound and picture both come from that file. Audio: decoded, mixed to mono, resampled to 16 kHz, then the 152 pilot features. Video: every frame resized to 640 pixels wide and passed to the MediaPipe face landmark model, with a new tracker for each clip. Output used: 51 facial expression scores (blendshapes, without `_neutral`), three head rotation angles and three head positions, each summarised by the six pilot functionals (342 features). The eight eye-direction scores form the group `gaze_`, the other 43 form `bs_`. The clip's confidence is the share of frames in which a face was found.

Data. The 18 development actors only. The archives of actors 2, 7, 13, 14, 18 and 21 are not downloaded, and the program refuses their clips.

Primary system, fixed now: early fusion with logistic regression on every frame. Models, grids, folds, seed, metrics, intervals and the four planned comparisons with Holm correction are those of the pilot.

Second question: does the front end matter? Per-actor macro F1 of the visual model and of early fusion is compared with the pilot's OpenFace versions by the same sign-flip test, Holm over these two. The audio track differs too (AAC in the MP4, WAV in the pilot), so the audio model is reported beside its pilot version without a test.

Exploratory: every 4th frame, with tracking rerun at that rate; white noise at 20, 10 and 0 dB as in amendment 4, but with a noise seed taken from the clip name; ablations.

Cost. A fresh process loads the fitted model and processes one clip from each development actor, chosen by a fixed rule, with 1, 2 and 4 CPU cores available. Measured from opening the MP4 to the class probabilities: time per clip, real-time factor, share of each step, start-up time and peak memory. Two warm-up clips are discarded. The features computed in the timing run are compared with those used in training.

These are development results. The front end was chosen for its speed before its accuracy was known, and the outcome is reported whether it is better or worse than OpenFace.

## Amendment 6: why the audio model fails at 20 dB (exploratory diagnosis, written before these runs)

Development actors only, WAV recordings, audio logistic regression, same folds, grid and noise as amendment 4. The failure itself is already known, so nothing here is confirmatory. Checks:

1. Noise scaling: measured signal-to-noise ratio over the whole clip and over the speech part that remains after trimming the clean clip.
2. Trimming: clip duration after trimming with and without noise, and the score when the noisy clip is cut at the clean clip's limits.
3. Onset: noise at 60, 50, 40, 30, 20, 10 and 0 dB.
4. Location: at 20 dB, only one feature group is noisy and the others clean, and the reverse. Shift of each feature in units of its training standard deviation.
5. Information or mismatch: the model is trained and tested at 20 dB. A score near the clean one means the information is still there and the clean-trained model is misled by shifted features.
6. Outside reference: the eGeMAPS functionals with the same classifier at 20 dB, to see whether the failure is specific to our features.
7. Error pattern: distribution of predicted emotions.

## Amendment 7: noise-aware fusion (cpu-v1-noise-aware-1), written before any run

Question. Can training on noisy sound, or a fusion weight that measures sound quality, stop fusion from falling below the visual model when the sound is noisy, and what does each add?

Data. The features and sound tracks of amendment 5 (MP4, 18 development actors, 1,080 clips), same six folds, grids and logistic regression. The sealed actors are not used. Real noise: first channel of DEMAND (Zenodo 1227121, CC BY 4.0).

Noise. Training: each clip appears clean and in three noisy copies, one each with white noise, DEMAND kitchen and DEMAND hallway. Each copy gets one of 25, 15 and 5 dB, in an order drawn per clip. Test: DEMAND meeting, cafeteria and office at 20, 10 and 0 dB. These types and levels never occur in training. The signal-to-noise ratio refers to the whole clip. The noise segment is drawn from the clip name. Only the sound is degraded.

Sound quality measure. The distance in dB between the 95th and 10th percentile of the level of 25 ms frames, taken from the untrimmed sound without knowledge of the noise.

Systems.
- Visual model.
- Clean-trained: audio, early fusion, late mean, reliability weighting (as before).
- Gate on the clean-trained audio model: p = w p_audio + (1 - w) p_visual, with w = sigmoid(a + b (quality - 20) / 10). The two numbers a and b minimise the log loss of inner out-of-fold predictions on the training clips and their noisy copies.
- Mixed-trained (clean and noisy copies): audio, early fusion, late mean, gate.
- Early fusion with modality dropout: training on clean clips plus copies whose audio, or whose visual features, are replaced by the training mean. No noise is used. This is a simple version of a published idea (Chumachenko et al.), not a reproduction of that system.

All copies of a clip, and of an actor, stay in the same fold.

Primary measure. For each actor, macro F1 averaged over the nine unseen noisy conditions.

Planned comparisons, exact paired sign-flip test on 18 actors, Holm over these four:
1. Mixed-trained gate against the visual model: does fusion stop being harmful, or even help?
2. Mixed-trained gate against mixed-trained early fusion: does measuring quality add anything to noisy training?
3. Mixed-trained against clean-trained early fusion: does noisy training help?
4. Clean-trained gate against reliability weighting: does measuring quality help when the audio model is left as it is?

We will say that a noise-aware system makes fusion safe only if its mean over the nine conditions is above the visual model with corrected p < 0.05, or say that it is not shown.

Exploratory: each condition separately, clean clips (the price of noisy training), white noise at 20, 10 and 0 dB (type seen, levels not), and artificial reverberation (exponentially decaying noise, 0.6 s decay time, no added noise). Extra computing time of the quality measure and the gate.

Limits known in advance. The development actors have been used many times, so this selects and explains and is no final test. DEMAND is one recording per place. Speech recorded in a studio and mixed with noise lacks the changes people make when they speak in noise.

## Amendment 8: noisy training together with modality dropout (cpu-v1-noise-combined-1), written before any run

Origin. Amendment 7 showed early fusion with noisy training as the best system in noise and early fusion with modality dropout as the best on clean clips. The idea to combine them comes from those results on the same 18 actors, so this test is weaker evidence than its p-values suggest. To limit that, the noise test uses three DEMAND places that no model or analysis has used: living room, restaurant and station, at 20, 10 and 0 dB, with new random segments.

System under test. Early fusion, logistic regression. The training clips and their three noisy copies (the same as in amendment 7) are used three times: complete, with the audio features replaced by their training mean, and with the visual features replaced by their training mean. Same folds, grid and inner validation as before.

Reference systems. Visual model, and early fusion with clean training, noisy training, and modality dropout.

Control. Repeating rows weakens the regularisation, because the penalty is fixed while the loss is a sum over rows. Two controls repeat the training rows three times without replacing anything: clean rows for the dropout system and noisy rows for the combined system. If a control matches its dropout system, dropout is not the cause.

Planned comparisons, exact paired sign-flip test on per-actor macro F1, Holm over these four:
1. New noise, mean of nine conditions: combined against visual.
2. New noise: combined against noisy training.
3. Clean clips: combined against noisy training.
4. Clean clips: combined against clean training.

Decision. The combined system replaces noisy training as the recommended system only if comparison 2 or 3 is significant in its favour and neither is significant against it. Otherwise the simpler noisy training stays.

Exploratory: combined against dropout on clean clips, the systems against their controls, the nine conditions of amendment 7, and clips with the audio or the video missing.

## Amendment 9: published audio-visual system (cpu-v1-published-av-1), written before any training

System. Chumachenko et al., arXiv:2201.11095, authors' repository at commit 65232ce, run without changes to its files: intermediate attention fusion (`ia`), modality dropout `softhard`, one head, 100 epochs, all other settings at the repository's defaults, seed 1. The visual branch starts from EfficientFace trained on AffectNet-7, as in the paper. A small launcher adapts two calls to current library versions (`librosa.load` arguments and `torch.load`). One system is run. The other fusion variants are not tried.

Data. The same 1,080 development clips and the same six outer folds as our systems. In each fold three of the 15 training actors, drawn with seed 20261227, choose the epoch by validation accuracy as the authors do, and 12 train. The authors used 16 training, four validation and four test actors, so scores are not directly comparable with their 81.58% accuracy. A seventh model is trained with 15 development actors and three validation actors for the sealed-actor test.

Preprocessing follows the authors' scripts: 15 frames taken from the first 3.6 s, MTCNN face box, 224 x 224 pixels, blue-green-red channel order as saved by their script, 3.6 s of sound at 22,050 Hz, ten MFCCs. Their script means to centre long clips but its condition is reversed and never does. We keep that behaviour. Differences: the sound comes from the MP4 file, as in our pipeline, and box edges outside the picture are cut at the border.

Conditions. Clean, the 18 real-noise conditions of amendments 7 and 8 with exactly the same noise signals, audio missing and video missing (inputs set to zero, as in the authors' evaluation).

Reporting. Macro F1 and accuracy with bootstrap intervals, on the same clips as our systems. Comparisons with our systems are descriptive. The system is trained on clean sound as published, so it is compared with our clean-trained systems first. The result is reported whatever it is. If accuracy is far below the published value, the logs are checked for faults before anything is said about the method.

Place. Kaggle with a graphics processor, because training takes about 31 hours per fold on our processor. Inference cost is measured on the processor of the other benchmarks.

Addition to amendment 9 (2026-12-26, before any training): the videos may come from the researcher's Kaggle dataset `ravdess-speech-subset`. An actor's copy is used only if all 60 files equal the official ones in size and CRC32 (`configs/cpu_v1/ravdess_video_crc.json`). Otherwise the official archive is downloaded.

Withdrawal of amendment 9 (2026-12-27, before any training). The researcher decided to leave the published system out, because training it needs a graphics processor. No score of it exists. The code and notebook stay in the repository unused. Consequence: the study contains no reproduced end-to-end published system, and the paper must say so.

## Amendment 10: published pretrained speech features (cpu-v1-w2v2-1), written before any score was computed

Origin. The mock review of 2026-12-29 asked for a published pretrained system that needs no graphics processor. Only the model's speed on random numbers had been measured when this was written.

Model. Wagner et al., wav2vec 2.0 large robust with 12 layers, fine-tuned by its authors on MSP-Podcast for arousal, dominance and valence, published as an ONNX file (Zenodo 6221127, CC BY-NC-SA 4.0). It is used frozen and unchanged. Its 1,024 pooled values of the last layer replace our 152 audio features. As in the authors' usage example it receives the whole clip at 16 kHz, without our silence trimming. RAVDESS is not in its stated fine-tuning data. This is a published feature extractor with our classifier, so it is no reproduction of a published end-to-end audio-visual system.

Data. The 1,080 development clips, same folds, inner validation and noise signals as amendments 7 and 8: clean, three noisy training copies, 18 test conditions. The six test actors are not used.

Systems, logistic regression. For each audio front end (ours, wav2vec 2.0): audio, early fusion, late mean fusion and reliability fusion, each with clean and with noisy training. Visual model as before. Runs with our features must reproduce the published numbers of this repository where the system already exists.

Planned comparisons, exact paired sign-flip test on per-actor macro F1, two-sided, Holm over these four. Noise is the mean over the 18 conditions, with noisy training.
1. Clean clips, clean training: early fusion with wav2vec 2.0 against early fusion with our features.
2. Noise: early fusion with wav2vec 2.0 against early fusion with our features.
3. Clean clips, clean training: early fusion with wav2vec 2.0 against the visual model.
4. Noise: early fusion with wav2vec 2.0 against the visual model.

Sensitivity. The grid for C ends at 0.1 and that end was sometimes chosen. All systems are refitted with C up to 10. The main grid stays the main result whatever this shows. Comparisons among late, reliability and early fusion with noisy training are exploratory.

Cost. Time and peak memory of the audio stage on one and four cores for the 18 benchmark clips, for both front ends.

Decision. All results are reported. If wav2vec 2.0 wins, the paper says that the cheap audio features lose accuracy and states the time they save. The final test on six actors is not repeated, so any system with wav2vec 2.0 has cross-validation scores only.
