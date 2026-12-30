# Held-out test

Does the gain from noisy training hold for unseen actors?

Data: actors 2, 7, 13, 14, 18 and 21, scored once on 2026-12-28.

Code in `src/presenq_cpu`: `experiments/sealed.py`, closed. Protocol: [SEALED_TEST_PLAN.md](../../docs/protocol/SEALED_TEST_PLAN.md).

## Commands

```bash
python scripts/check_historical_holdout.py results/historical_holdout
```

## Results

Handcrafted early fusion gains 0.138 in noise (0.060 to 0.216, 6 of 6 actors, one-sided p = 0.016). wav2vec 2.0 was not part of this test. The program refuses to score again.

- [historical_holdout](../../results/historical_holdout)
