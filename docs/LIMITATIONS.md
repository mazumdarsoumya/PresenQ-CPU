# Limitations

## Data

- RAVDESS holds acted emotion, two sentences and studio recordings. The results do not extend to spontaneous emotion.
- All development results come from repeated use of the same 18 actors. They may be optimistic.
- Six held-out actors were tested once, with handcrafted features only. Six is a small number, and one actor scored far below the others.
- No wav2vec 2.0 system has been tested on unseen speakers.

## Noise

- Noise was added by computer. People speak differently in real noise.
- Each DEMAND place is one recording. The worst condition rests on one restaurant.
- The twelve further places are all cafes and restaurants. The cafe is the unit of that test, and the speakers are the development actors.
- The signal-to-noise ratio is averaged over the whole clip, pauses included. It is higher during speech.
- Blur and darkness were simulated at one strength each.

## Statistics

- The tests treat actors as independent, although the models of different folds share training actors.
- Holm's correction holds within each family of tests. There is no correction over all families.
- A difference that is not significant does not show equality.

## Computation

- Timings come from one shared virtual machine. Another machine will give others.
- The programs read complete files. The real-time factor below one says nothing about latency in a live system, which was not built.
- Memory was measured in separate runs, one per configuration.

## Comparison with other work

- No published architecture was reproduced. Published accuracies on RAVDESS rest on other data splits, so there is no ranking against them.

## Reproduction

- The study ran in one Linux environment with Python 3.13. Windows, macOS, Kaggle and Colab have not been tried.
- The full chain from a fresh download was not repeated for this release. [../REPRODUCIBILITY.md](../REPRODUCIBILITY.md) says which parts were.
