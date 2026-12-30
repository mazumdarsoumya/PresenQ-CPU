# Statistics: what each number means

| Number | How it is made | What it does not cover |
| --- | --- | --- |
| Macro F1 in score tables | All out-of-fold predictions of a condition pooled, F1 per class, mean over eight classes | Differs slightly from the mean of per-actor scores |
| Mean over noise conditions | Mean of the 18 pooled scores (six places by three levels) | Three levels of one recording are not independent |
| Worst condition | Lowest of the 18 scores | A minimum is noisy and low by selection. The bootstrap interval picks the worst condition anew in each resample |
| Interval of a score | 2,000 bootstrap resamples of whole actors, 2.5th and 97.5th percentile, fixed predictions | Variation from refitting, dependence between fold models |
| Paired difference with p | Macro F1 per actor, averaged over the conditions named, difference between two systems, exact two-sided sign-flip test over all 2^18 signs | Treats actors as independent although fold models share training actors |
| Corrected p | Holm within the family stated in the protocol | Other families, and the many looks at the same 18 actors since the pilot |
| Interval over cafes | 2,000 resamples of twelve cafes and 18 actors together | New speakers |
| p over cafes | Exact two-sided sign-flip test over all 2^12 signs, the cafe is the unit | New speakers, places other than cafes and restaurants |
| Final test | One-sided exact sign-flip test on six actors, fixed order, run once | Smallest possible p is 1/64 one-sided. Same sentences and studio as in training |
| Interval of the final test | t interval over six actors | Assumes roughly normal differences |

Rules kept in the paper: a difference that is not significant is never called equal; no interval over clips is shown as if it were over actors; planned and exploratory comparisons are named as such; development and final-test scores are never pooled.

Families of tests:

1. Pipeline, amendment 5: four comparisons. Second family: two front-end comparisons.
2. Noise-aware fusion, amendment 7: four.
3. Combined training, amendment 8: four.
4. Final test: two, one-sided, fixed order.
5. Speech features, amendment 10: four.
6. Adaptive gate, `docs/protocol/specs_protocol.md` part B: two.
7. Voices in training, part G: three.
8. Twelve cafes, part H: four.

Each family is corrected by itself. No correction across families was planned or is claimed.

Recomputation: every checker in `scripts/check_*.py` recalculates scores and p values from saved predictions with its own code for F1, the sign-flip test and Holm.
