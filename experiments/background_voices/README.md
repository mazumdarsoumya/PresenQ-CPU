# Background voices

Do voices in training help where the noise is full of voices?

Data: words of 239 speakers from Speech Commands, training only.

Code in `src/presenq_cpu`: `augmentation/voices.py`, `experiments/babble.py`. Protocol: [specs_protocol.md](../../docs/protocol/specs_protocol.md).

## Commands

```bash
presenq extract-features --steps voices
```

```bash
presenq evaluate --parts voices
```

## Results

For wav2vec 2.0 fusion, voices gain 0.113 in the restaurant at 0 dB (mean of five segments, 18 of 18 actors) and 0.029 over all 18 conditions. The handcrafted system does not gain: its mean in noise goes from 0.660 to 0.647.

- [development/specs_babble](../../results/development/specs_babble)
