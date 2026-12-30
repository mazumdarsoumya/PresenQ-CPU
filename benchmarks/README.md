# Benchmark

How long does the complete program take on a CPU, from an MP4 file to eight class probabilities, and how much memory does it need?

## Setup

| Item | Value |
| --- | --- |
| Processor | Intel Xeon, 2.10 GHz, virtual machine with 4 logical CPUs, 15 GB memory. The machine is shared, so other users may have caused load |
| System | Linux, kernel 6.18.44, Python 3.13 |
| Packages | numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, librosa 1.1.0, mediapipe 1.5.0, onnxruntime 1.32.0, all in `manifest_bench.json` |
| Threads | process bound to one or four cores, ONNX Runtime with the same number of threads |
| Clips | 18, one per development actor, mean length 3.7 s |
| Timings | 54 per configuration: three fresh processes, two warm-up clips each that are not counted |
| Included | reading and decoding, sound features, face model, visual features, classifier |

## Measured

`k` is the frame step: 1 uses every frame, 4 every fourth. RTF is processing time divided by clip length. Peak memory comes from separate runs with one core.

| Audio | k | Median, 1 core (ms) | 95th percentile | RTF | Median, 4 cores (ms) | RTF | Peak memory (MB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Handcrafted | 1 | 1,627 | 2,152 | 0.45 | 1,596 | 0.43 | 474 |
| Handcrafted | 2 | 1,091 | 1,515 | 0.30 | 869 | 0.23 | 475 |
| Handcrafted | 4 | 743 | 970 | 0.20 | 626 | 0.17 | 475 |
| wav2vec 2.0 | 1 | 2,418 | 3,435 | 0.68 | 1,853 | 0.51 | 1,564 |
| wav2vec 2.0 | 2 | 1,836 | 2,297 | 0.50 | 1,186 | 0.32 | 1,565 |
| wav2vec 2.0 | 4 | 1,505 | 1,917 | 0.42 | 924 | 0.26 | 1,562 |

Cold start, from process creation to the first prediction, with every frame and one core: 4.0 s and 6.6 s. The face model takes 3.8 MB of storage and the speech model 661 MB. Nothing in this table is estimated.

Files: `results/development/specs/bench.csv`, `bench_clips.csv`, `bench_memory.csv` and `manifest_bench.json`.

## Reading the numbers

An RTF below one means that a finished file is processed faster than it plays. It says nothing about delay in a live system, which was not built. The first memory measurement was wrong and was repeated, see the log in [specs_protocol.md](../docs/protocol/specs_protocol.md). Older timings of single stages in `results/development/benchmark` must not be added up to a total.

## Run it

The programs need Linux and the data of level 3 in [REPRODUCIBILITY.md](../REPRODUCIBILITY.md). Nothing else should run meanwhile.

```bash
presenq benchmark
```
