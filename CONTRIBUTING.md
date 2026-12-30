# Contributing

Corrections and questions are welcome through the issue tracker. This is the record of a finished study, so its results stay as they are.

## Rules

- Do not change files in `results/`, `docs/protocol/`, `configs/experiments/` or `data/splits/`. New experiments get new files and a protocol written before the run.
- Do not score, tune or train anything on the held-out actors 2, 7, 13, 14, 18 and 21.
- CPU only: no GPU packages, no GPU execution providers.
- Add no recordings, model weights, keys, passwords or personal data.
- Synthetic input is for software tests. Never report its scores as results.
- Report results that speak against the hypothesis as well.

## Before a pull request

```bash
pip install -e ".[dev]"
```

```bash
make check
```

This runs `ruff`, all tests and `presenq reproduce`.
