# Degraded video

What happens when sound and picture are both poor?

Data: blur (standard deviation 8 pixels at 640 pixels width) and darkness (brightness times 0.1 plus sensor noise).

Code in `src/presenq_cpu`: `augmentation/video.py`, `experiments/specs.py`, `babble.py`. Protocol: [specs_protocol.md](../../docs/protocol/specs_protocol.md).

## Commands

```bash
presenq extract-features --steps video
```

```bash
presenq evaluate --parts specs voices
```

## Results

With blurred video, wav2vec 2.0 fusion trained with voices falls to 0.626 in noise, below the same system's audio alone (0.680). Trained on clean video, fusion is no protection against a poor picture.

- [development/specs/summary_blur.csv](../../results/development/specs/summary_blur.csv)
- [development/specs/summary_dark.csv](../../results/development/specs/summary_dark.csv)
- [development/specs_babble](../../results/development/specs_babble)
