# Fewer video frames

How much accuracy does it cost to skip frames?

Data: every, every second or every fourth frame.

Code in `src/presenq_cpu`: `experiments/specs.py`, `babble.py`, `pipeline.py`. Protocol: [specs_protocol.md](../../docs/protocol/specs_protocol.md).

## Commands

```bash
presenq evaluate --parts pipeline specs voices
```

```bash
presenq benchmark
```

## Results

Every fourth frame cuts the median time on one core from 1,627 to 743 ms (handcrafted) and from 2,418 to 1,505 ms (wav2vec 2.0). No test of equal accuracy was made.

- [development/specs/summary.csv](../../results/development/specs/summary.csv)
- [development/specs/bench.csv](../../results/development/specs/bench.csv)
- [development/specs_babble](../../results/development/specs_babble)
