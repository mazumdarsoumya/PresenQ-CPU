# Spectrum-matched stationary noise

Is it the voices that help, or their spectrum?

Data: stationary noise with the long-term spectrum of the voices, same levels and number of copies.

Code in `src/presenq_cpu`: `spectrum_noise` in `augmentation/noise.py`, `experiments/babble.py`. Protocol: [specs_protocol.md](../../docs/protocol/specs_protocol.md).

## Commands

```bash
presenq evaluate --parts voices
```

## Results

Voices beat the stationary control by 0.085 in the restaurant at 0 dB (17 of 18 actors) and by 0.037 on average in the twelve cafes.

- [development/specs_babble/planned_comparisons.csv](../../results/development/specs_babble/planned_comparisons.csv)
