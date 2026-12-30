# Feature ablation

What do single choices contribute?

Data: development actors.

Code in `src/presenq_cpu`: `experiments/run_extra.py`, `pipeline.py`, `specs.py`. Protocol: [specs_protocol.md](../../docs/protocol/specs_protocol.md).

## Commands

```bash
presenq evaluate --parts pipeline specs
```

## Results

Covers groups of handcrafted features, silence trimming, fusion rules and calibration. The adaptive gate lost both planned comparisons with early fusion and was not adopted.

- [development/pipeline](../../results/development/pipeline)
- [development/exploratory](../../results/development/exploratory)
- [development/specs/calibration.csv](../../results/development/specs/calibration.csv)
- [development/specs/gate_weights.csv](../../results/development/specs/gate_weights.csv)
