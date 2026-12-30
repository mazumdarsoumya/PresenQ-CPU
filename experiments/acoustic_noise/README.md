# Acoustic noise

When does fusion fall below vision?

Data: six DEMAND places at 20, 10 and 0 dB.

Code in `src/presenq_cpu`: `experiments/run_robustness.py`, `noise_diagnosis.py`, `noise_combined.py`, `w2v2.py`. Protocol: [historical_protocol.md](../../docs/protocol/historical_protocol.md).

## Commands

```bash
presenq evaluate --parts noise_combined wav2vec
```

## Results

Trained on clean sound, handcrafted early fusion is below vision in all 18 conditions and wav2vec 2.0 early fusion in 9 of 18.

- [development/noise_diagnosis](../../results/development/noise_diagnosis)
- [development/noise_combined](../../results/development/noise_combined)
- [development/w2v2](../../results/development/w2v2)
- [development/specs/macro_f1_by_condition.csv](../../results/development/specs/macro_f1_by_condition.csv)
