# Clean recognition

Do sound and picture together beat each alone on clean clips?

Data: development actors, clean clips.

Code in `src/presenq_cpu`: `experiments/pipeline.py`, `experiments/w2v2.py`. Protocol: [historical_protocol.md](../../docs/protocol/historical_protocol.md).

## Commands

```bash
presenq extract-features --steps sound clean
```

```bash
presenq evaluate --parts pipeline
```

## Results

Handcrafted fusion reaches 0.696 against 0.612 for vision alone when trained on clean sound. With wav2vec 2.0 it reaches 0.841.

- [development/pipeline](../../results/development/pipeline)
- [development/w2v2](../../results/development/w2v2)
