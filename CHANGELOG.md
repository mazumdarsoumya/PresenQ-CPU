# Changelog

## 1.0.0 (prepared 2026-12-29, not released)

First version of PresenQ-CPU as a repository of its own. The study was made in a private research repository, and its code, protocols and results were moved here.

- Package `presenq_cpu` with an installable command line, `presenq`.
- Results, protocols and configurations copied without change. Only the README files next to the results got new paths.
- Functions moved without change of their syntax trees, except: the entry point of the held-out test refuses to score, and two reporting functions read the new folders.
- New: `presenq_cpu.experiments.sound` writes the sound tracks that the feature programs read. In the research repository this step existed only as an uncommitted script.
- New: downloads with checksums, a comparison of new results with stored ones, a claim map, tests and a CPU-only workflow.
- `scripts/check_noise_aware.py` now compares the per-actor file with the stored one. Before, it wrote the file again.

Version numbers 0.0.1 and 0.0.2 of the research repository belong to another part of that project, a video codec, and not to this package.
