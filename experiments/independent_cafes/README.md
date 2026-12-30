# Twelve further cafes

Does the gain from voices hold in places that no system had seen?

Data: twelve cafes and restaurants of TUT Acoustic Scenes 2016 at 0 dB.

Code in `src/presenq_cpu`: `experiments/cafes.py`. Protocol: [specs_protocol.md](../../docs/protocol/specs_protocol.md).

## Commands

```bash
presenq prepare-data cafes
```

```bash
presenq extract-features --steps cafes
```

```bash
presenq evaluate --parts cafes
```

## Results

Standard 0.691, stationary 0.710, voices 0.747. The gain of 0.056 (0.025 to 0.093) appears in 12 of 12 cafes. The places are independent of the training data. The speakers are the development actors.

- [acoustic_environments/specs_cafes](../../results/acoustic_environments/specs_cafes)
