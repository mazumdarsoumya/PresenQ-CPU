# Sealed-actor test plan (cpu-v1-sealed-1)

Status: APPROVED by the researcher on 2026-12-25, with both recommendations of section 9: one-sided tests, and one run after the published system is reproduced (cut-off 15 January 2027). Changed by the researcher on 2026-12-27, before any sealed recording was downloaded: the published system is left out so that no graphics processor is used anywhere. Section 9, decision 2 no longer applies, the test scores the seven systems of section 3 only, and it need not wait. A second go-ahead is still required before the sealed data is opened (section 7, step 3). Nothing in this plan has been run. The video archives of the six sealed actors have not been downloaded and none of their recordings has been opened.

## 1. Purpose

All results so far come from the same 18 development actors, who were used many times. This test asks once whether the two main findings hold for six people that no model, feature statistic or choice has used: RAVDESS actors 7, 13, 21 (men) and 2, 14, 18 (women), 360 clips.

## 2. What six actors can show

An exact sign-flip test on six actors has 64 sign patterns, so the smallest possible p value is 0.031 two-sided and 0.016 one-sided. The usual correction for four tests could never give a significant result. `tools/sealed_power.py` let every group of three men and three women among the development actors stand in for the test set. The last column shows the chance if the true effect is half as large, which is plausible because effects found on reused actors tend to be too large.

| Comparison | Development difference | Mean difference positive | p at most 0.05, one-sided | Same, half the effect |
|---|---|---|---|---|
| Noise: noisy vs clean training | +0.176 | 100% | 100% | 36% |
| Clean: early fusion vs audio | +0.222 | 100% | 100% | 58% |
| Noise: noisy training vs vision | +0.054 | 97% | 33% | 9% |
| Clean: early fusion vs vision | +0.095 | 99% | 39% | 8% |

The test can confirm the first two. For the last two it can only estimate the size, and a result that is not significant would say little.

## 3. Systems, fixed

All are logistic regressions on the features of the MP4 pipeline, configuration `cpu-v1-pipeline-1`, every video frame.

1. Audio, clean training.
2. Visual.
3. Early fusion, clean training.
4. Early fusion, noisy training. This is the recommended system.
5. Late fusion, mean, clean training.
6. Late fusion with reliability weighting, clean training.
7. Early fusion with modality dropout, clean training.

Each system is trained once on all 1,080 development clips. C is chosen by five-fold cross-validation grouped by actor within those clips, with the grid used so far. The noisy training copies are the ones of amendment 7. No other system is scored, with the exception in section 9, decision 2.

## 4. Test conditions

- Clean clips.
- Noise: the six DEMAND places of amendments 7 and 8 (meeting, cafeteria, office, living room, restaurant, station) at 20, 10 and 0 dB, 18 conditions, new random segments with seed 20270101. No place occurs in training.

## 5. Measure and tests

For each actor, macro F1 over the eight emotions. The noise score is its mean over the 18 conditions.

Two confirmatory tests, exact paired sign-flip, one-sided in the direction found in development, alpha 0.05, in this fixed order. Test 2 counts only if test 1 passes, which keeps the overall error at 5% without a correction.

1. Noise: system 4 above system 3.
2. Clean: system 3 above system 1.

The two-sided p values are printed next to them.

Two estimates without a claim of significance: system 4 against 2 in noise, and system 3 against 2 on clean clips. Each is given as mean difference, 95% t interval over six actors, and the six single values.

Also reported for every system: pooled macro F1, accuracy, MCC, confusion matrix of systems 3 and 4, and the score in every noise condition. The dropout system's clean score is descriptive.

## 6. Wording fixed in advance

- Test passes: "confirmed on six unseen actors".
- Test fails, difference positive: "same direction on six unseen actors, not confirmed".
- Difference zero or negative: "not reproduced on six unseen actors". This goes into the abstract.
- Estimates: "higher" or "lower on six unseen actors", with the interval, never "significantly".

All results are published whatever they are. The recommended system stays the one named here. It is not exchanged for another that happens to score higher on the test actors.

## 7. Order of work

1. The researcher approves this plan and answers section 9. The approval is logged and the plan is committed.
2. The test program is written and tried on development actors only: train on 12, test on 6. Its code and the seven trained models are committed with checksums.
3. The researcher gives a second, separate go-ahead to open the sealed data.
4. The six archives are downloaded from Zenodo 1188976 and compared with their published MD5 values. Features are computed and scored in one run.
5. Results, predictions and a manifest are committed before anyone changes the paper.

The program refuses to run without a recorded approval, or when a result file already exists.

## 8. If something goes wrong

- A crash before any score is shown: fix the fault, log it, start again.
- A clip that cannot be decoded, or in which no face is found: visual features are set to the training mean. The clip stays in the test and is counted.
- A fault found after scores were seen: both the original and the corrected result are reported, with the reason.
- Nothing is tuned after the scores are seen. After the run these actors are no longer unseen and cannot serve as a final test again.

## 9. Decisions for the researcher

1. One-sided tests. Recommended, because the direction is fixed in advance and a difference in the other direction would count as a failure. The alternative is two-sided tests, which pass only if all six actors agree. In the table's setting with full effects, that lowers the chance from about 100% to 67% for both tests.
2. Timing. Recommended: wait until the published audio-visual system (arXiv:2201.11095) has been reproduced on the development actors, then score it in the same single run as an eighth, descriptive system. If it is not ready by 15 January 2027, run without it, since the submission closes on 13 February 2027. The alternative is to run now. The published system could then never be compared on unseen actors.

## 10. Limits that remain

The six actors speak the same two sentences in the same studio as the development actors. The test therefore covers new people only. New sentences, rooms, cameras and real presentations remain untested.
