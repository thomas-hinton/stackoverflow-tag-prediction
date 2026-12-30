# Comparison report: Linear tagger versus Transformer tagger

This report compares the two Taggers of the project on the frozen test split, justifies the
modelling and engineering choices, and states the limitations and next steps. Domain terms
(Question, Title, Tag, Supported tag, Tagger, Suggestion, Score, Score cut-off) are used as
defined in the [glossary](../GLOSSARY.md). The tables and charts of section 6 come from the
Release named below, trained by the CT workflow on GitHub-hosted runners; the prose quotes
the Release it was checked against.

<!-- report-source:start analysis-checked-against=v1.3.0 -->
**Figures from Release [v1.5.0](https://github.com/thomas-hinton/stackoverflow-tag-prediction/releases/tag/v1.5.0)**, commit `b05321d`. Its Taggers were trained and evaluated on 4,193 Questions with a Supported tag (2,935 train, 629 validation, 629 test), out of 4,709 Questions in the dataset, and 87 Supported tags. The tables and charts of section 6 come from that Release.

> [!NOTE]
> The hand-written analysis was last checked against Release v1.3.0, not v1.5.0: the figures it quotes may differ from the tables and charts.
<!-- report-source:end -->

**Contents**

1. [Assignment mapping](#1-assignment-mapping)
2. [Problem and data](#2-problem-and-data)
3. [Method](#3-method)
4. [Choice of the Linear tagger](#4-choice-of-the-linear-tagger)
5. [Choice of the Transformer tagger](#5-choice-of-the-transformer-tagger)
6. [Results](#6-results)
7. [Discussion](#7-discussion)
8. [From PoC to production](#8-from-poc-to-production)
9. [Limitations](#9-limitations)
10. [Improvements](#10-improvements)

[Regenerating this report](#regenerating-this-report) after a new Release is at the end.

## 1. Assignment mapping

The assignment asks for one machine learning model and one deep learning model that suggest
Tags for a StackOverflow Question. The project delivers them as two Taggers behind one
contract, one CLI, one HTTP API and one Docker image:

| Assignment | Tagger | What it is |
| --- | --- | --- |
| The **"machine learning model"** | **Linear tagger** | TF-IDF on word and character n-grams, then one-vs-rest logistic regression (one binary model per Supported tag) |
| The **"deep learning model"** | **Transformer tagger** | DistilBERT (`distilbert-base-uncased`) fine-tuned on CPU with a multi-label head |

Both [glossary](../GLOSSARY.md) entries, *Linear tagger* and *Transformer tagger*, record the
same mapping. Both Taggers read the same input (a Title), are trained and evaluated on the same
frozen split, and turn their Scores into Suggestions through the same Suggestion policy, so the
comparison below isolates the model.

## 2. Problem and data

**Task.** Given the Title of a Question, return a ranked Suggestion list: one to five Supported
tags, each with a Score, the estimated probability that the Tag applies. It is multi-label
classification: a Question carries one to five Tags.

**Dataset.** [`data/stackoverflow_posts.csv`](../data/stackoverflow_posts.csv) has 9,999 rows,
one per (Question, Tag) pair, with the post id, the Tag and the Title. It holds **4,609
Questions** and **682 Tags**. Post ids around 1.9 million date the Questions to about 2009.

**Integrity findings** (issue #4, [exploration notebook](../notebooks/01_data_exploration.ipynb)):

| Finding | Consequence for data preparation |
| --- | --- |
| A Tag is literally named `null`, which pandas reads as a missing value by default | The CSV is read with missing-value detection off, so `null` stays a Tag; a truly empty Tag or Title fails loudly |
| `tag_position` has gaps for some Questions: the export dropped some of their Tags | Positions are ignored; a Question's Tags are the set of its rows |
| Exactly 9,999 data rows, which looks like an export limit | The last Question may have lost Tags; nothing can recover them |
| No duplicated row, no Title disagreement within a Question, `tag_id` ↔ `tag_name` one-to-one | These invariants are asserted on load, so a new export that breaks them fails |

Titles are short: the 95th percentile is 15 words and the 99th 19 words (29 DistilBERT
tokens).

**Supported tags.** The Tags follow a long tail: 83 Tags appear in a single Question and 481 of
the 682 in fewer than 10. A Tag is a Supported tag when at least **N = 20** Questions carry it
([ADR 0003](adr/0003-supported-tag-frequency-cutoff.md)). This gives **86 Supported tags** and
keeps **89.0 % of the Questions** (509 of 4,609 are dropped because none of their Tags is
supported) and 64.6 % of the (Question, Tag) pairs.

Rare Tags are excluded on purpose. A Tagger cannot learn a Tag from one or two Titles, and a
Tag with under two expected test examples has a per-Tag F1 that is 0 or 1 by chance, which
turns macro-F1 into noise. The rule behind N = 20 is that every Supported tag must expect at
least 3 test Questions (0.15 × N ≥ 3), which also gives it about 14 training Questions. N = 10
would keep 201 Tags but leave the rarest with 1.5 expected test examples; N = 50 would keep
only 33 Tags and drop over a fifth of the Questions.

## 3. Method

**Frozen split.** The 4,100 remaining Questions are split per Question into 70 % train
(2,870), 15 % validation (615) and 15 % test (615). The split is iteratively stratified on Tags
([ADR 0004](adr/0004-iteratively-stratified-frozen-split.md)), so every Supported tag gets at
least 14 training, 3 validation and 3 test Questions. It draws every random choice from one
seeded generator and is committed in `data/splits/`. The **prepare** job of every CT run
regenerates it from the raw CSV and `config.toml` and fails if a single byte differs, so both
Taggers of a Release are always compared on the same Questions.

**Suggestion policy.** Both Taggers produce one Score per Supported tag; the shared Suggestion
policy ranks them, keeps those at or above the Tagger's Score cut-off, and returns **at least
1 and at most 5** Suggestions. At least one, because a Question always has a Tag and an empty
answer is useless to the person tagging; at most five, because StackOverflow allows five Tags.

**Score cut-off tuning on validation only.** After fitting, `train` tries every cut-off from
0.01 to 0.99 (step 0.01) on the validation split, through the full Suggestion policy, and keeps
the one with the best micro-F1 (ties to the smallest). The test split is never read during
training; a test replaces `test.jsonl` with garbage and checks that the cut-off does not change.
Each Tagger gets its own cut-off: 0.45 for the Linear tagger, 0.27 for the Transformer tagger.
Details: [Score cut-off tuning](metrics.md#score-cut-off-tuning).

**Metrics** (all on the test split; exact conventions in [docs/metrics.md](metrics.md)):

| Metric | Definition | Why it matters |
| --- | --- | --- |
| micro-F1 (and micro-precision, micro-recall) | F1 over every (Question, Supported tag) decision of the Suggestion lists, pooled | The overall quality a user sees; dominated by **frequent Tags**. It is the metric the cut-off is tuned for and the quality gate checks. |
| macro-F1 | Unweighted mean of the per-Tag F1 over all 86 Supported tags | Every Tag counts the same, so it reflects the **rare Tags**: a Tagger that never suggests a Tag gets 0 for it. |
| P@k, R@k (k = 1, 3, 5) | On the top k Tags by Score: share of them that are true (P@k), and share of the true Tags found (R@k), averaged over Questions | **Ranking quality independent of the cut-off**: P@1 is "is the first Suggestion right?", R@5 is "are the true Tags in the five best?" |

## 4. Choice of the Linear tagger

The Linear tagger is TF-IDF on word 1- and 2-grams plus TF-IDF on character 2- to 5-grams
within word boundaries, followed by one logistic regression per Supported tag (liblinear,
`C = 10`, balanced class weights). Settings: [`config.toml`](../config.toml), `[linear_tagger]`.

**Why logistic regression rather than a linear SVM or Naive Bayes:**

- **It gives probabilities natively.** The Suggestion policy compares Scores of 86 different
  Tags with **one global Score cut-off**; that only makes sense if a Score of 0.6 means about
  the same for every Tag. Logistic regression outputs a probability per Tag directly, with no
  extra step. A linear SVM outputs a distance to its margin, which has no probability scale and
  differs between Tags; it would need an extra calibration step (Platt scaling with
  cross-validation) and more data spent on it.
- **Its accuracy is close to, here slightly above, a linear SVM** on the same features.
- **Naive Bayes is clearly less accurate** on these Titles. It is often cited for poorly
  calibrated probabilities, because it assumes the n-grams are independent. That is **not** what
  this data shows: its calibration is about the same as logistic regression's, so accuracy, not
  calibration, is what rules it out here.

Supporting evidence, from [`scripts/compare_linear_models.py`](../scripts/compare_linear_models.py)
(same features, same split, cut-off tuned on validation for each model; calibration error is the
expected calibration error with 10 bins, lower is better):

| Model | Score cut-off | micro-F1 | macro-F1 | P@1 | R@5 | Calibration error, all pairs | Calibration error, Scores ≥ 0.1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Logistic regression (the Linear tagger)** | 0.45 | **0.509** | **0.463** | **0.611** | **0.694** | **0.008** | 0.129 |
| Linear SVM (sigmoid of decision values) | 0.47 | 0.497 | 0.452 | 0.592 | 0.670 | 0.227 | 0.227 |
| Complement Naive Bayes | 0.78 | 0.419 | 0.235 | 0.535 | 0.666 | 0.011 | 0.113 |

The logistic regression row reproduces the released Linear tagger exactly (micro-F1 0.509,
macro-F1 0.463). Its calibration is good overall (0.008), but that figure is dominated by the
many negatives scored near 0; where the cut-off decides (Scores ≥ 0.1) it is off by 0.13 on
average, as is Naive Bayes (0.11). "Reasonably calibrated" therefore means good enough for one
global cut-off tuned on validation, not exact probabilities; per-Tag cut-offs or calibration
([Improvements](#10-improvements)) would address the rest. The SVM row is deliberately
uncalibrated, to show what its raw margins give: a sigmoid of them is far from a probability
(0.23). Platt scaling would fix that at the cost of cross-validated fits, while its accuracy
would stay below logistic regression's. Naive Bayes needs a cut-off of 0.78 and still loses
0.09 micro-F1 and half of the macro-F1.

**Why character n-grams.** The word tokenizer keeps runs of letters and digits only, so `c#`
becomes `c`, `.net` becomes `net` and `c++` becomes `c`: three different Tags collapse onto two
tokens. Character n-grams within word boundaries (`" c#"`, `"c# "`, `".net"`, `"++ "`) keep the
punctuation that tells them apart. They also match parts of compound identifiers
(`NullPointerException`, `ArrayList`, `asp.net-mvc`) and survive typos, which matters with
2,870 short training Titles.

## 5. Choice of the Transformer tagger

The Transformer tagger fine-tunes **DistilBERT** (`distilbert-base-uncased`, 66 million
parameters) **on CPU**, rather than BERT-base on a GPU. [ADR 0001](adr/0001-distilbert-fine-tuned-on-cpu.md)
records the decision; in short:

- **Hardware constraint.** The only GPU available (GeForce MX130, 2 GB) is too small and too old
  for current PyTorch builds. Colab would put training in an interactive notebook outside the
  repository.
- **Short Titles, small dataset.** Titles are about 15 words and there are 2,870 training
  Questions. DistilBERT is 40 % smaller and about 60 % faster than BERT-base while keeping most
  of its accuracy; a larger model would mostly add training time and overfitting risk here.
- **Reproducible training on GitHub runners.** On CPU, the CT workflow trains it on a standard
  GitHub-hosted runner (4 vCPUs, 2 physical cores) in under 30 minutes, inside the 6-hour job limit, from a
  commit, with no machine outside GitHub.

**Multi-label head.** The standard DistilBERT classification head on the first token's
representation (a hidden layer, dropout, then one output per Supported tag: 86), a sigmoid per
output and a binary cross-entropy loss
(`problem_type="multi_label_classification"`). Each sigmoid output is that Tag's Score, so the
Suggestion policy and the cut-off tuning are the same as for the Linear tagger.

**Training settings** (`[transformer_tagger]` in [`config.toml`](../config.toml), and the v1.3.0
metrics file):

| Setting | Value |
| --- | --- |
| Optimiser | AdamW, learning rate 1e-4, weight decay 0.01, linear schedule with 10 % warm-up |
| Batch size, epochs | 16, at most 10 (180 steps per epoch) |
| Epoch kept | the one with the best validation micro-F1; early stopping after 2 epochs without improvement |
| Maximum sequence length | 29 tokens, the 99th percentile of the training Titles |
| CPU threads | 2 (one per physical core of the runner) |
| Epoch kept in v1.3.0 | 9 of 10 (validation micro-F1 0.525) |
| Training time in v1.3.0 | 22 min 56 s on a GitHub-hosted runner |

The default learning rate of 5e-5 with batch 32 left the model on a plateau where it predicts
the Tag frequencies (validation micro-F1 0.13) and early stopping ended the run. A higher rate,
twice as many steps per epoch and a patience of 2 get past it, as the
[training curve](metrics.md#results-on-the-test-split) shows: micro-F1 jumps at epoch 3, then
climbs slowly.

## 6. Results

The metrics tables below are generated from the two metrics files of the Release named at the top
(committed in [`docs/report-data/`](report-data/), one directory per Release) by
`so-tagger docs`; see [Regenerating this report](#regenerating-this-report).

<!-- report-tables:start -->
Generated from the metrics files of Release v1.5.0: test split (629 Questions, 87 Supported tags), commit b05321d.

### Headline metrics

| Metric | Linear tagger | Transformer tagger |
| --- | --- | --- |
| micro-F1 | 0.508 | 0.503 |
| micro-precision | 0.526 | 0.547 |
| micro-recall | 0.490 | 0.466 |
| macro-F1 | 0.464 | 0.369 |
| P@1 | 0.610 | 0.599 |
| P@3 | 0.309 | 0.316 |
| P@5 | 0.215 | 0.214 |
| R@1 | 0.457 | 0.454 |
| R@3 | 0.624 | 0.644 |
| R@5 | 0.708 | 0.709 |
| Suggestions per Question | 1.47 | 1.34 |
| Score cut-off | 0.45 | 0.24 |
| Training time | 7 s | 29 min 11 s |

### Best and worst Supported tags by F1

#### Linear tagger: best 10 Supported tags by F1

| Rank | Tag | F1 | Precision | Recall | Support |
| --- | --- | --- | --- | --- | --- |
| 1 | `regex` | 1.000 | 1.000 | 1.000 | 9 |
| 2 | `oracle` | 1.000 | 1.000 | 1.000 | 3 |
| 3 | `wcf` | 1.000 | 1.000 | 1.000 | 3 |
| 4 | `apache-flex` | 0.933 | 1.000 | 0.875 | 8 |
| 5 | `eclipse` | 0.923 | 1.000 | 0.857 | 7 |
| 6 | `django` | 0.857 | 0.900 | 0.818 | 11 |
| 7 | `apache` | 0.857 | 1.000 | 0.750 | 4 |
| 8 | `git` | 0.857 | 1.000 | 0.750 | 4 |
| 9 | `facebook` | 0.857 | 0.750 | 1.000 | 3 |
| 10 | `perl` | 0.800 | 0.800 | 0.800 | 5 |

#### Linear tagger: worst 10 Supported tags by F1

| Rank | Tag | F1 | Precision | Recall | Support |
| --- | --- | --- | --- | --- | --- |
| 1 | `cocoa-touch` | 0.000 | 0.000 | 0.000 | 5 |
| 2 | `security` | 0.000 | 0.000 | 0.000 | 5 |
| 3 | `silverlight` | 0.000 | 0.000 | 0.000 | 5 |
| 4 | `winapi` | 0.000 | 0.000 | 0.000 | 5 |
| 5 | `datetime` | 0.000 | 0.000 | 0.000 | 4 |
| 6 | `math` | 0.000 | 0.000 | 0.000 | 4 |
| 7 | `swing` | 0.000 | 0.000 | 0.000 | 4 |
| 8 | `user-interface` | 0.000 | 0.000 | 0.000 | 4 |
| 9 | `visual-c++` | 0.000 | 0.000 | 0.000 | 4 |
| 10 | `file` | 0.000 | 0.000 | 0.000 | 3 |

#### Transformer tagger: best 10 Supported tags by F1

| Rank | Tag | F1 | Precision | Recall | Support |
| --- | --- | --- | --- | --- | --- |
| 1 | `nhibernate` | 1.000 | 1.000 | 1.000 | 4 |
| 2 | `oracle` | 1.000 | 1.000 | 1.000 | 3 |
| 3 | `wcf` | 1.000 | 1.000 | 1.000 | 3 |
| 4 | `perl` | 0.889 | 1.000 | 0.800 | 5 |
| 5 | `apache-flex` | 0.875 | 0.875 | 0.875 | 8 |
| 6 | `eclipse` | 0.857 | 0.857 | 0.857 | 7 |
| 7 | `facebook` | 0.857 | 0.750 | 1.000 | 3 |
| 8 | `django` | 0.842 | 1.000 | 0.727 | 11 |
| 9 | `regex` | 0.800 | 1.000 | 0.667 | 9 |
| 10 | `excel` | 0.800 | 1.000 | 0.667 | 3 |

#### Transformer tagger: worst 10 Supported tags by F1

| Rank | Tag | F1 | Precision | Recall | Support |
| --- | --- | --- | --- | --- | --- |
| 1 | `database` | 0.000 | 0.000 | 0.000 | 9 |
| 2 | `arrays` | 0.000 | 0.000 | 0.000 | 7 |
| 3 | `image` | 0.000 | 0.000 | 0.000 | 6 |
| 4 | `oop` | 0.000 | 0.000 | 0.000 | 6 |
| 5 | `performance` | 0.000 | 0.000 | 0.000 | 6 |
| 6 | `cocoa-touch` | 0.000 | 0.000 | 0.000 | 5 |
| 7 | `forms` | 0.000 | 0.000 | 0.000 | 5 |
| 8 | `security` | 0.000 | 0.000 | 0.000 | 5 |
| 9 | `silverlight` | 0.000 | 0.000 | 0.000 | 5 |
| 10 | `visual-studio-2008` | 0.000 | 0.000 | 0.000 | 5 |
<!-- report-tables:end -->

### Charts

Drawn from the same metrics files by `so-tagger docs`.

<!-- report-charts:start -->
![Grouped bar chart of the test metrics of the Taggers of Release v1.5.0 on 629 test Questions, one bar per Tagger (Linear tagger, then Transformer tagger) for each metric: micro-F1 0.51 and 0.50, macro-F1 0.46 and 0.37, P@1 0.61 and 0.60, P@3 0.31 and 0.32, P@5 0.21 and 0.21, R@1 0.46 and 0.45, R@3 0.62 and 0.64, R@5 0.71 and 0.71.](images/report/metrics-comparison.png)

*Look at macro-F1: the metric where the Taggers differ most (0.464 for the Linear tagger, 0.369 for the Transformer tagger).*

![Two horizontal bar charts for the Linear tagger of Release v1.5.0: on the left its 10 best Supported tags by test F1, from regex at 1.00 down to perl at 0.80; on the right its 10 worst, all at F1 0.00, from cocoa-touch to file, each bar labelled with the number of test Questions carrying the Tag.](images/report/linear-tag-f1.png)

*Look at the n labels: 12 Supported tags of the Linear tagger score F1 0, with 3 to 5 test Questions each.*

![Two horizontal bar charts for the Transformer tagger of Release v1.5.0: on the left its 10 best Supported tags by test F1, from nhibernate at 1.00 down to excel at 0.80; on the right its 10 worst, all at F1 0.00, from database to visual-studio-2008, each bar labelled with the number of test Questions carrying the Tag.](images/report/transformer-tag-f1.png)

*Look at the n labels: 31 Supported tags of the Transformer tagger score F1 0, with 3 to 9 test Questions each.*
<!-- report-charts:end -->

### Qualitative comparison

Ten hand-picked Titles, not taken from the dataset: clear ones, ambiguous ones, an off-topic
one and a non-English one. Both Taggers of Release v1.3.0, with the Score of each Suggestion
(from [`scripts/compare_taggers.py`](../scripts/compare_taggers.py)).

| Title | Linear tagger | Transformer tagger |
| --- | --- | --- |
| How do I parse JSON in Python? | `python` 1.00<br>`json` 0.99 | `javascript` 0.68<br>`jquery` 0.28<br>`json` 0.27 |
| Center a div horizontally with CSS | `css` 1.00<br>`html` 0.98<br>`javascript` 0.54 | `css` 0.92<br>`html` 0.77 |
| Best way to store passwords in a MySQL database from PHP | `php` 1.00<br>`mysql` 0.99<br>`sql` 0.47 | `mysql` 0.97<br>`php` 0.90 |
| NullPointerException when iterating over an ArrayList | `java` 0.78 | `c++` 0.17 |
| How to merge two branches without losing history? *(ambiguous: no tool named)* | `git` 0.47 | `.net` 0.10 |
| Converting a string to a DateTime in C# | `c#` 1.00<br>`string` 0.99<br>`datetime` 0.98<br>`asp.net` 0.52 | `c#` 0.76<br>`string` 0.52 |
| Why is my program slow? *(ambiguous: no language named)* | `c++` 0.25 | `python` 0.12 |
| Window does not repaint after resize *(ambiguous)* | `javascript` 0.68 | `.net` 0.08 |
| What is the best recipe for chocolate cake? *(off-topic)* | `algorithm` 0.39 | `javascript` 0.29 |
| Comment lire un fichier texte ligne par ligne en Java ? *(French)* | `java` 1.00 | `java` 0.97 |

What it shows:

- **Explicit keywords**: the Linear tagger gets every one, with high Scores and often one
  relevant Tag more (`string`, `datetime` for the C# Title). The Transformer tagger gets most
  of them but not all: on "How do I parse JSON in Python?" it suggests `javascript` first, then
  `jquery` and `json`, and misses `python`, a frequent Tag named in the Title.
- **Implicit keywords**: the Linear tagger links `NullPointerException` and `ArrayList` to
  `java` through character n-grams; the Transformer tagger, which has seen them a handful of
  times, does not.
- **Uncertainty**: on the ambiguous and off-topic Titles, the Transformer tagger's single
  Suggestion has a low Score (0.08 to 0.29), a usable "I don't know" signal. The Linear
  tagger is overconfident on two of them (`javascript` 0.68 for a desktop window, `algorithm`
  0.39 for a recipe).
- **Non-English**: both find `java` from the one English word; neither understands French.

### Latency and footprint

| Measure | Linear tagger | Transformer tagger |
| --- | --- | --- |
| Latency per Title, in process, median (95th percentile) | 14.4 ms (17.8 ms) | 21.8 ms (32.5 ms) |
| Latency per request through the API in the container, median (95th percentile) | 19.6 ms (26.6 ms) | 19.1 ms (30.0 ms) |
| Tagger archive in the Release (unpacked) | 11 MB (16 MB) | 247 MB (269 MB) |
| Training time in the CT workflow (GitHub-hosted runner, 2 threads) | 8 s | 22 min 56 s |
| Runtime dependencies in the image | scikit-learn, NumPy, FastAPI | + PyTorch CPU and `transformers`; PyTorch alone is about 0.8 GB of the 1.11 GB virtual environment |

**Method.** Measured on a laptop (Intel Core i7-8850H, 6 cores and 12 threads, WSL 2, Docker
29). The in-process latency, the archive sizes and the training times are those of v1.3.0; the
latency through the API and the image's size and memory were measured once, on the v1.0.0 image,
whose Taggers have the same architecture and input length.

- *In process*: [`scripts/compare_taggers.py`](../scripts/compare_taggers.py) calls
  `Tagger.suggest`, the same call the API makes, on one Title at a time: 20 warm-up calls, then
  the 615 test Titles three times; PyTorch limited to 2 threads.
- *Through the API*: `docker compose up` with the `v1.0.0` image (both Taggers, PyTorch's default
  threads), then 200 sequential `POST /suggest` per Tagger with test Titles from a client on the
  same machine; the first 20 are discarded.

**The whole image** holds both Taggers: **1.53 GB unpacked, 0.61 GB to download**. With both
Taggers loaded it used about 420 MiB of memory after the latency run (limit 1 GiB in
[`compose.yaml`](../compose.yaml)); [docs/operations.md](operations.md#running-the-image)
records a cold start of about 7 s from `docker run` to `/health` answering 200.

Through the API, the two Taggers cost about the same per request: the request handling adds a
few milliseconds to both, and the Transformer tagger is fast on inputs of at most 29 tokens. Its
tail is longer (95th percentile 30 to 32 ms), and it uses every core it is given. Neither Tagger
is a bottleneck for an interactive use.

## 7. Discussion

**Which Tagger wins on which metric.**

- **micro-F1 is a tie within the noise** (0.509 against 0.490). The difference, 0.019, stays
  inside the Transformer tagger's run-to-run noise: four CT runs of the same commit gave it 0.490
  to 0.512 ([quality-gate floors](operations.md#quality-gate-floors)), and v1.3.0 landed at the
  bottom of that range. The Linear tagger scores 0.509 on every run.
- **Ranking is slightly better with the Transformer tagger** beyond the first Suggestion: P@3
  0.320 against 0.306, R@3 0.644 against 0.619, R@5 0.710 against 0.694, while P@1 favours the
  Linear tagger (0.611 against 0.590). When it is unsure of a Tag it still ranks it well, so a
  user choosing among five Suggestions gets the true Tags a little more often.
- **Rare Tags are much better with the Linear tagger**: macro-F1 0.463 against 0.342. The
  Transformer tagger has **F1 0 on 33 of the 86 Supported tags**, the Linear tagger on 12.

Per Tag, the Linear tagger has the higher F1 on 45 Tags, the Transformer tagger on 25 (16 ties).
The split follows support:

| Test Questions with the Tag | Supported tags | Mean F1, Linear | Mean F1, Transformer |
| --- | --- | --- | --- |
| 3 to 5 | 41 | **0.406** | 0.199 |
| 6 to 10 | 23 | **0.483** | 0.419 |
| 11 to 30 | 13 | **0.546** | 0.521 |
| over 30 | 9 | **0.552** | 0.542 |

**Why.** The Transformer tagger has one shared network and learns every Tag from the same
gradient; a Tag with 14 training Titles contributes almost nothing to a loss summed over 86
outputs, and its sigmoid rarely climbs above the cut-off of 0.27. The Linear tagger trains one
independent model per Tag with balanced class weights, so a rare Tag gets as much attention as
a frequent one. Conversely, the gap closes as the Tags get frequent: above 30 test Questions the
two Taggers are level on average (0.552 against 0.542), and on `php` and `java` the pretrained
language model generalises beyond the surface words: F1 0.647 against 0.547 for `php`, 0.558
against 0.523 for `java`.

**Where they disagree.** The Suggestion lists differ on 419 of the 615 test Questions, mostly
by one or two Tags: 156 differ by one Tag present in only one list, 207 by two (usually one Tag
swapped for another), and 56 by three or more. On 23 test Questions only the Linear tagger is
exactly right while the Transformer tagger finds no true Tag; on 16 it is the reverse. Four
examples of each (from `scripts/compare_taggers.py`):

| Test Title | True Supported tags | Linear tagger | Transformer tagger |
| --- | --- | --- | --- |
| Cubic image converter? | `image` | `image` 1.00 | `html` 0.04 |
| Apache Options -Indexes configuration not working | `apache` | `apache` 0.43 | `java` 0.05 |
| Does the token generated by Google's AuthSub change when a user logs into your application for the 2nd or 3rd time? | `authentication` | `authentication` 0.66 | `ruby-on-rails` 0.04 |
| itoa recursively | `c` | `c` 0.28 | `java` 0.70 |
| What style to use when naming types in C | `c` | `c#` 0.77 | `c` 0.81 |
| is '\_\_all\_\_' only for 'from some import *' | `python` | `php` 0.39 | `python` 0.72 |
| What kind of API response does this script produce? | `php` | `python` 0.69<br>`javascript` 0.61 | `php` 0.98 |
| Browsing the JDK docs more efficiently | `java` | `sql` 0.16 | `java` 0.95 |

Error analysis:

- **Literal keywords favour the Linear tagger.** `image`, `apache` and `authentication` are rare
  Tags whose name, or a word close to it, is in the Title; a per-Tag model with the word as a feature finds them, the Transformer tagger
  had too few examples to tie its output to the word.
- **`c` against `c#` is a weakness of the Linear features.** The word tokenizer reduces both to
  `c`, and the character n-grams around a one-letter word are weak evidence, so a Title ending
  in "in C" is suggested `c#`, the far more frequent Tag. The Transformer tagger's WordPiece
  tokenizer keeps `#` as its own token and tells them apart.
- **Context favours the Transformer tagger.** "JDK", "`__all__`" and "script" with "API
  response" name no language; the pretrained model draws on what it learned about which words
  co-occur with Java, Python or PHP.
- **Both fail on the same kind of Question**: vague Titles with no technology named, where
  even a human could not pick the Tag from the Title alone (see the body, [Limitations](#9-limitations)).

**Cost versus benefit of the Transformer tagger.** For a tie on micro-F1 within the noise, a
small gain on ranking and a large loss on rare Tags, it costs about 170 times the training time
(23 min against 8 s), a 22-times larger artifact (247 MB against 11 MB), about 0.8 GB of PyTorch
in the image, and scores that move by up to 0.02 micro-F1 from one run to the next. On this
dataset the **Linear tagger is the better default**, which is why the API serves it unless
`"tagger": "transformer"` is asked. The Transformer tagger earns its place where its strengths
matter: ranking five Suggestions for a person to choose from, some frequent Tags such as `php`,
and a low Score as an honest "unsure" signal. It would likely pull ahead with more training
data, which a pretrained model uses better than TF-IDF does.

## 8. From PoC to production

The project started as a proof of concept (a notebook and a Linear tagger trained on a laptop)
and ended as a lifecycle that runs entirely on GitHub: every change is reviewed and tested,
every Tagger is trained from a commit, gated on quality and released with its metrics, and the
image that serves it is built from that Release. A Streamlit demo UI, shipped as a second image
built from the same Release, lets anyone try both Taggers in the browser without a terminal. The light image of the API
and the demo image are deployed on Render's free plan, so the demo is public at
<https://so-tagger-demo.onrender.com>: it serves only the Linear tagger (the free plan's 512 MB cannot hold PyTorch) and
sleeps after 15 minutes without traffic, taking about a minute to wake up.

```mermaid
flowchart LR
    subgraph dev ["Code: every change"]
        issue["GitHub issue"] --> branch["branch<br/>type/N-slug"]
        branch --> pr["pull request<br/>Closes #N"]
        pr --> ci["CI workflow<br/>ruff, mypy, pytest,<br/>hadolint, shellcheck"]
        ci -->|"green and up to date"| merge["squash merge<br/>into main"]
    end
    subgraph ct ["Training: on demand"]
        dispatch(["CT workflow<br/>workflow_dispatch"]) --> prepare["prepare<br/>split reproducible?"]
        prepare --> train["train, evaluate,<br/>package<br/>both Taggers"]
        train --> gate{"quality gate<br/>test micro-F1<br/>above floor?"}
        gate -->|"both pass"| release["Release vX.Y.Z<br/>2 Tagger archives,<br/>2 metrics files"]
        gate -->|"one fails"| stop["no Release"]
    end
    subgraph cd ["Delivery"]
        cdwf["CD workflow<br/>build, smoke test"] --> ghcr["GHCR images: API and demo UI<br/>vX.Y.Z, latest"]
        ghcr --> up["docker compose up<br/>API :8000, demo :8501"]
        ghcr --> render["Render free plan<br/>light API + demo UI<br/>public URL"]
    end
    merge --> dispatch
    release --> cdwf
```

*Look at the gate: nothing reaches GHCR unless both Taggers pass, and only from a Release.*

| Stage | Where |
| --- | --- |
| Conventions: issue per change, branch naming, Conventional Commits, squash merge, protected `main` | [README, Contributing](../README.md#contributing) |
| CI on every pull request and push to `main` | [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) |
| CT: train, evaluate, gate and release both Taggers | [`.github/workflows/ct.yml`](../.github/workflows/ct.yml), chaining the reusable [train](../.github/workflows/ct-train.yml) and [publish](../.github/workflows/ct-publish.yml) blocks |
| CD: build, smoke-test and push the API image and the demo image of a Release | [`.github/workflows/cd.yml`](../.github/workflows/cd.yml) |
| Demo UI: a Streamlit thin client of the API, in its own image without Tagger or PyTorch | [README, Demo](../README.md#demo), [operations guide](operations.md#the-demo-image) |
| Public demo: the light API image and the demo image on Render's free plan, Linear tagger only | [https://so-tagger-demo.onrender.com](https://so-tagger-demo.onrender.com), [operations guide](operations.md#deploying-on-render) |
| Releases, each with both Taggers and their metrics files | [Releases page](https://github.com/thomas-hinton/stackoverflow-tag-prediction/releases) |
| Decisions | [ADR 0001](adr/0001-distilbert-fine-tuned-on-cpu.md) (DistilBERT on CPU), [ADR 0002](adr/0002-github-releases-for-model-artifacts.md) (Releases for Taggers), [ADR 0003](adr/0003-supported-tag-frequency-cutoff.md) (Supported tags), [ADR 0004](adr/0004-iteratively-stratified-frozen-split.md) (frozen split), [ADR 0005](adr/0005-split-frozen-per-release.md) (split frozen per Release) |

![The GitHub Actions page of the successful CT run that published v1.3.0 from main: status Success, and the job graph inputs, then the train block (train / prepare, a matrix of 2 training jobs, train / results), then the publish block, then deliver (image, light image, demo image) and summary, every job with a green check.](images/screenshots/github-ct-run.png)

*Look at the job graph: CT chains the reusable train block, whose two training jobs run as one matrix, and the publish block, then calls CD.*

![The GitHub Release page of v1.0.0, released by github-actions from commit 2d5663f: its notes hold the side-by-side table of both Taggers' test metrics, Score cut-offs and training times, then the frequency cut-off and dataset sizes.](images/screenshots/github-release-v1.png)

*Look at the author: `github-actions` published it from commit `2d5663f`, not a person.*

![The GitHub Container Registry page of the stackoverflow-tag-prediction image: public, latest version v1.0.0, the docker pull command, and the list of tagged versions from v0.1.0 to v1.0.0.](images/screenshots/github-ghcr-package.png)

*Look at the version list: one public image per Release, with `latest` on v1.0.0.*

## 9. Limitations

- **Title-only input.** The Taggers never read the Question body, which holds most of the
  information (code, error messages). Vague Titles such as "Why is my program slow?" cannot be
  tagged well by any model.
- **English only.** Both Taggers are trained on English Titles; `distilbert-base-uncased` is an
  English model. A French Title only works when it contains an English technology name.
- **Rare Tags are never suggested.** 596 of the 682 Tags are below the Supported tag cut-off,
  so a Question about one of them gets other Tags or none of the right ones.
- **At least one Suggestion, even for an off-topic Title.** The Suggestion policy always
  returns one Tag; for "What is the best recipe for chocolate cake?" the caller must read the
  low Score as the signal. The Linear tagger's Scores are not always low enough (0.39 here).
- **A small, dated dataset.** 4,100 usable Questions from around 2009: the Supported tags
  reflect that year (`silverlight`, `delphi`, `apache-flex`, `visual-studio-2008`), and newer
  technologies are missing.
- **A single global Score cut-off per Tagger.** One cut-off for 86 Tags favours the frequent
  ones; a rare Tag with systematically lower Scores is rarely suggested.
- **Image size.** The image is 1.53 GB unpacked, mostly PyTorch for the Transformer tagger,
  although the Linear tagger alone needs a fraction of it.
- **The public demo serves only the Linear tagger and sleeps.** Render's free plan gives 512 MB
  of memory, too little for PyTorch, and spins the services down after 15 minutes without
  traffic: the first visit after that waits about a minute.
- **Transformer scores vary between runs.** Hosted runners differ in CPU, and the same commit
  gives a test micro-F1 between 0.490 and 0.512.

## 10. Improvements

- **Experiment tracking with MLflow.** Each run's parameters, metrics and artifacts are traced
  through Releases and metrics files today; MLflow would make comparing many training runs (and
  the hyperparameter search below) much easier.
- **Using Question bodies.** The single largest expected gain: the body names the language,
  libraries and errors. Code blocks would need their own handling (truncation or a code-aware
  model).
- **Per-Tag Score cut-offs.** Tune one cut-off per Tag on validation, falling back to the global
  one for Tags with too few validation Questions; it should mostly help rare Tags and macro-F1.
- **Iterative stratification.** Already used for the frozen split
  ([ADR 0004](adr/0004-iteratively-stratified-frozen-split.md)). The next step is iteratively
  stratified k-fold cross-validation, so that the cut-off and the hyperparameters are chosen on
  more than 615 validation Questions and the results come with a confidence interval.
- **Hyperparameter search.** `C`, the n-gram ranges and the class weights for the Linear
  tagger; the learning rate, batch size and number of epochs for the Transformer tagger, whose
  validation micro-F1 was still rising at epoch 10.
- **Model distillation or quantisation for a smaller image.** Dynamic int8 quantisation of
  DistilBERT, or ONNX Runtime instead of PyTorch at inference, would cut the image and the
  Tagger archive substantially; a Linear-only image variant would be a fraction of the size.
- **A public hosted demo.** The image already runs anywhere Docker does; hosting it (with the
  demo web interface of issue #15) would let anyone try both Taggers without installing
  anything.

## Regenerating this report

The tables and charts come from the metrics files of a Release, never from figures typed by
hand. After a new Release `vX.Y.Z`, one command from the repository root regenerates them, with
the other generated blocks of the documentation (the README's version examples and the
operations guide's Production release):

```bash
scripts/refresh_report.sh vX.Y.Z
```

[The script](../scripts/refresh_report.sh) downloads the Release's metrics files to
`docs/report-data/vX.Y.Z/`, then runs `so-tagger docs --release-tag vX.Y.Z`. The command
rewrites only the text between the `<!-- NAME:start -->` and `<!-- NAME:end -->` lines of the
report, the README and the operations guide, and redraws the three PNGs in
`docs/images/report/`; a second run with the same input changes nothing, and a missing or
unbalanced marker fails before any file is written.

The prose is never rewritten. The start marker of the block at the top of this report,
`<!-- report-source:start analysis-checked-against=vX.Y.Z -->`, names the Release the prose
was last checked against; while it differs from the Release the figures come from, the block shows a note
saying so. After rereading sections 5 to 7 against the new tables, set it to the new Release by
hand and run the command again. The qualitative comparison, the latency
and the disagreements come from `scripts/compare_taggers.py`, run on the extracted Tagger
archives of the Release:

```bash
uv run --extra transformer python scripts/compare_taggers.py \
  --linear-dir DIR --transformer-dir DIR
```

The screenshots of section 8 are regenerated with
`uv run --group docs docs-screenshots --only github-release-v1` (and `github-ct-run`,
`github-ghcr-package`): update their URLs in [`docs/screenshots.toml`](screenshots.toml) to the
new Release and CT run first.
