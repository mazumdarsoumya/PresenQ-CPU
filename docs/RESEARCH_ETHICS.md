# Research ethics

## What the software does and does not do

It assigns one of eight portrayed emotions to a short clip of an actor. It does not measure what a person feels. Expression scores describe the position of the face.

Do not use it to judge applicants, pupils, patients, employees or suspects. It is no clinical, psychological or presentation-quality tool, and nothing here supports claims about intelligence, personality, competence, engagement or intentions. Laws may restrict emotion recognition in some settings, for example at work and in education. Users have to check this themselves.

## People in the data

The study collected no new data from people. It used published recordings of professional actors and of volunteers under the terms of their authors. This repository contains no recording, face image or voice. Actors appear by their RAVDESS number only.

The author has not stated whether the institution requires an ethics review for secondary use of public recordings. No approval is claimed here.

## Fairness

Every development and test speaker is one of 24 actors of one dataset, speaking English. Performance for other ages, accents, languages or skin tones is unknown. Scores differ strongly between actors (`per_actor*.csv` in `results/`).

## Honest reporting

- The held-out test is described with the correction of an earlier wrong statement about downloads.
- Planned comparisons that failed are reported.
- Exploratory results are named as such.
- The help of a language model is disclosed in the README and in the manuscript.
