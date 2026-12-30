# Noise augmentation

Does training with noise bring the benefit of fusion back?

Data: training noise white, `DKITCHEN`, `OHALLWAY`. Test noise from other places.

Code in `src/presenq_cpu`: `experiments/noise_aware.py`, `noise_combined.py`, `specs.py`. Protocol: [historical_protocol.md](../../docs/protocol/historical_protocol.md).

## Commands

```bash
presenq extract-features --steps noise_aware noise_combined wav2vec
```

```bash
presenq evaluate --parts noise_aware noise_combined wav2vec
```

## Results

Handcrafted early fusion rises from 0.489 to 0.660 on average in noise and is above vision in all 18 conditions. wav2vec 2.0 fusion rises from 0.580 to 0.780 but stays below vision in the restaurant at 0 dB (0.512 against 0.612).

- [development/noise_aware](../../results/development/noise_aware)
- [development/noise_combined](../../results/development/noise_combined)
- [development/specs/summary.csv](../../results/development/specs/summary.csv)
