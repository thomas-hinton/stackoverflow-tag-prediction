# StackOverflow Tag Prediction

Suggests relevant tags for a StackOverflow question, learned from historical tagged questions.

## Language

### Data

**Question**:
A StackOverflow post as represented in the dataset, identified by its post id and described only by its title.
_Avoid_: Post, sample, row

**Title**:
The short English sentence summarising a Question; the only text the models read.
_Avoid_: Body, text, content

**Tag**:
A topic label attached to a Question by its author (e.g. `python`, `mysql`); a Question carries one to five Tags.
_Avoid_: Label, category, class

**Supported tag**:
A Tag frequent enough in the dataset to be learned and suggested; Tags below the frequency cut-off are never suggested.
_Avoid_: Vocabulary, known tag, target

**Split**:
The assignment of every prepared Question to exactly one of three sets, train, validation and test, frozen per Release.
_Avoid_: Partition, fold

**Previous split**:
The Split of the Production release, which the Split of the next Release extends rather than redraws, so that no test Question was seen in training by the Production release.
_Avoid_: Base split, old split

### Prediction

**Tagger**:
A trained model that turns a Title into a Suggestion list. The project has exactly two.
_Avoid_: Classifier, predictor, model (alone)

**Linear tagger**:
The Tagger built on classic machine learning; it is the assignment's "machine learning model".
_Avoid_: ML model, baseline

**Transformer tagger**:
The Tagger built on a fine-tuned pretrained language model; it is the assignment's "deep learning model".
_Avoid_: DL model, BERT model

**Suggestion**:
A Top tag proposed for a Title because its Score reaches the Score cut-off, together with its Score.
_Avoid_: Prediction, output, result

**Score**:
The estimated probability that a Supported tag applies to the Title.
_Avoid_: Confidence, weight, logit

**Tuned cut-off**:
A Tagger's own Score cut-off, tuned on the validation split for the best micro-F1; it is the Score cut-off applied when the caller chooses none, and the one evaluation measures.
_Avoid_: Default threshold, optimal threshold

**Score cut-off**:
The minimum Score a Top tag needs to become a Suggestion for one request: chosen by the caller, or the Tagger's Tuned cut-off when none is chosen.
_Avoid_: Threshold (alone), confidence level

**Top tags**:
The five Supported tags with the highest Scores for a Title, ranked by descending Score, whether or not they reach the Score cut-off.
_Avoid_: Top-k, candidates, runners-up

**Suggestion policy**:
The shared rule that turns per-Tag Scores into Top tags and a Suggestion list: rank by Score, keep the five best, and suggest those at or above the Score cut-off.
_Avoid_: Post-processing, decoding

**Suggestion list**:
The Top tags whose Score reaches the Score cut-off; it may be empty when no Top tag reaches it.
_Avoid_: Top-k, prediction set

**Tagger catalogue**:
What the API says about every Tagger kind, loaded or not: its display name, its description and, when loaded, its version, Tuned cut-off and number of Supported tags. Clients read it instead of their own constants.
_Avoid_: Registry, model list

### Evaluation

**Metrics file**:
The JSON record `evaluate` writes for one Tagger on one split: its scores plus what is needed to trace the run. Its schema is in `docs/metrics.md`.
_Avoid_: Report, results, scores file

**Quality gate**:
The check a Tagger must pass before it is released: its test micro-F1 must reach the floor set for its kind in `config.toml`.
_Avoid_: Threshold (alone), acceptance test

### Delivery

**Release**:
A GitHub Release tagged `vMAJOR.MINOR.PATCH` that carries, per Tagger, its archive and its Metrics file; the API images are built from one Release, and a Tagger's version is the tag of the Release it was packaged for.
_Avoid_: Model version, build, deployment

**Light image**:
The variant of the API image that serves only the Linear tagger, without PyTorch, tagged `vX.Y.Z-linear`; the full image, tagged `vX.Y.Z`, serves both Taggers.
_Avoid_: Slim image, lite image

**Production release**:
The latest published Release, the one deployed; a Candidate is compared with it before being published.
_Avoid_: Champion, old model, current model

**Candidate**:
The pair of Taggers trained on a new dataset and not yet published; it becomes a Release only if each Tagger passes its Quality gate and is not worse than the same kind in the Production release.
_Avoid_: Challenger, new model

**Outcome**:
What a pipeline run concludes: *passed*, *rejected* (a Quality gate, the comparison with the Production release or CI failed) or *error* (a verdict is missing, which says nothing about the Candidate).
_Avoid_: Status, result, failure (alone)
