# StackOverflow Tag Prediction

[![CI](https://github.com/thomas-hinton/stackoverflow-tag-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/thomas-hinton/stackoverflow-tag-prediction/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/thomas-hinton/stackoverflow-tag-prediction?label=release)](https://github.com/thomas-hinton/stackoverflow-tag-prediction/releases/latest)
[![GHCR image](https://img.shields.io/badge/image-ghcr.io-2496ED?logo=docker&logoColor=white)](https://github.com/thomas-hinton/stackoverflow-tag-prediction/pkgs/container/stackoverflow-tag-prediction)

Given the Title of a StackOverflow Question, this project returns a ranked list of up to five
Tags, each with its Score (the estimated probability that the Tag applies). Two Taggers are
trained on historical tagged Questions and served side by side: the **Linear tagger** (TF-IDF
and one-vs-rest logistic regression) is the assignment's **machine learning model**, and the
**Transformer tagger** (DistilBERT fine-tuned on CPU) is its **deep learning model**. They are
trained, gated on quality and released by GitHub Actions, and served by an HTTP API in a Docker
image. A [Streamlit demo UI](#demo) shows them side by side in the browser, and a
[public demo](https://so-tagger-demo.onrender.com) serves the Linear tagger online. The
[comparison report](docs/report.md) compares them and justifies every choice.

## Quickstart with Docker

On a machine with only Docker, from a clone of the repository (or with just
[`compose.yaml`](compose.yaml)):

```bash
docker compose up        # pulls the API and demo images from ghcr.io (see Demo below)
```

In another terminal:

```bash
curl -s -X POST http://127.0.0.1:8000/suggest \
  -H 'Content-Type: application/json' \
  -d '{"title": "How do I parse JSON in Python?"}'
```

<!-- readme-suggest-example:start -->
```json
{"tagger":"linear","version":"v1.5.0","score_cutoff":0.45,"suggestions":[{"tag":"python","score":0.999760417623193},{"tag":"json","score":0.9902810532193043}],"below_cutoff":[{"tag":"xml","score":0.42527367169696006},{"tag":"html","score":0.16023247404925262},{"tag":"iphone","score":0.10238565209620948}]}
```
<!-- readme-suggest-example:end -->

The answer holds the five Top tags of the Title, split at the Score cut-off it applied: here the
Linear tagger's Tuned cut-off, since the request chose none. Add `"tagger": "transformer"` to the
body to ask the Transformer tagger, and `"score_cutoff": 0.3` to choose the Score cut-off. The interactive API
documentation is at <http://127.0.0.1:8000/docs>. `docker compose up` runs the latest Release;
to pin one:

<!-- readme-pinned-release:start -->
```bash
SO_TAGGER_IMAGE_TAG=v1.5.0 docker compose up   # pins Release v1.5.0 instead of the latest one
```
<!-- readme-pinned-release:end -->

The other settings, the image's measurements and how to build it yourself are in
[docs/operations.md](docs/operations.md#running-the-image).

## Demo

A small Streamlit page lets anyone try the Taggers in the browser, without a terminal: type a
Title or click an example (a clear one, an ambiguous one and an off-topic one), pick the
**Linear** tagger, the **Transformer** tagger or **Both**, and read each Suggestion list with
its Scores and the served version. By default each Tagger applies its own Tuned cut-off;
unticking **Use each Tagger's Tuned cut-off** shows a slider whose Score cut-off, between 0 and
1, every Tagger asked applies, so both can be compared at the same Score cut-off. Each column
states the Score cut-off the API applied and whether it is the Tuned cut-off, and lists the Top
tags below it greyed out under the Suggestions; when no Top tag reaches it, a message says so.
It is a thin client of the API: it calls only `GET /taggers` and `POST /suggest` and never
loads a Tagger. The name, description and version of each Tagger come from the API's catalogue.
A Tagger missing from the deployment is shown as "not available" while the other still answers;
an invalid Title or Score cut-off, or an API that is down or still waking up, gets a plain
message.

![Streamlit demo page titled StackOverflow Tag Suggestions in the Both view: a status line
listing the API address, the Linear tagger at version dev and the Transformer tagger as not
available; the Title "How do I parse JSON in Python?" entered from the clear example, the Linear,
Transformer and Both radio with Both selected, the checkbox "Use each Tagger's Tuned cut-off"
unticked and below it the slider "Score cut-off, applied by every Tagger asked" at 0.50, the
Suggest Tags button and three example buttons (clear, ambiguous, off-topic); below, two columns
side by side, the Linear tagger column stating version dev and Score cut-off 0.50, chosen, the
Tag python with a 94% Score bar, then "Top tags below the Score cut-off of 0.50:" and sql at 8%,
javascript at 6% and css at 5% greyed out, the Transformer tagger column showing an info box
"The Transformer tagger is not available on this deployment."; a footer with one line per
Tagger, "Linear tagger: TF-IDF and one-vs-rest logistic regression: the assignment's machine
learning model." and "Transformer tagger: Fine-tuned DistilBERT: the assignment's deep learning
model.", then links to the repository and the comparison
report](docs/images/screenshots/demo-both.png)

*The **Both** view at a chosen Score cut-off of 0.50: the Linear tagger suggests `python` at 94% and greys out the Top tags below the Score cut-off, while the Transformer tagger, missing from this deployment, degrades to a notice. The status line, column headings, notice and footer all come from the Tagger catalogue (`GET /taggers`).*

With the API running (`uv run so-tagger serve`, or `docker compose up`), from a clone:

```bash
uv run --extra demo so-tagger demo        # http://127.0.0.1:8501, calling http://127.0.0.1:8000
uv run --extra demo so-tagger demo --api-url http://127.0.0.1:8080 --port 8502
```

The API's base URL comes from `--api-url` or `SO_TAGGER_API_URL`, and the port from `--port` or
`SO_TAGGER_DEMO_PORT`. Without the `demo` extra the command says how to install it. Compose
starts the demo next to the API on <http://127.0.0.1:8501> (`SO_TAGGER_DEMO_PORT` changes the
host port); its image holds no Tagger and no PyTorch
([docs/operations.md](docs/operations.md#the-demo-image)).

## Deployment

**Public demo: <https://so-tagger-demo.onrender.com>.** It serves only the **Linear tagger**: the Transformer tagger is
shown as "not available", because the free plan's 512 MB of memory cannot hold PyTorch. It runs
on Render's free plan, so it **sleeps after 15 minutes without traffic**: the first visit after
that takes about a minute, while the page and then the API wake up. Its API answers at
<https://so-tagger-api.onrender.com> (`/taggers`, `/suggest`, `/health`, `/docs`).

The demo can be hosted for free on [Render](https://render.com): the
[`render.yaml`](render.yaml) Blueprint declares the light image of the API (Linear tagger only) and
the demo UI as two free web services pulled from GHCR, and
[Deploying on Render](docs/operations.md#deploying-on-render) walks through it step by step,
with the free plan's limits and troubleshooting.

## Live demo in a terminal

To show the API working in a terminal, start it in a first terminal, then run the demo script
in a second one:

```bash
docker compose up
scripts/demo_api.sh
```

The script prints `GET /health` (which Taggers are loaded, their Release version and their
number of Supported tags), then asks `POST /suggest` the Linear tagger and the Transformer tagger
for the same three Titles at their Tuned cut-off: a clear one (a technology is named), an
ambiguous one and an off-topic one. It then asks each Tagger again for the ambiguous Title at a
chosen Score cut-off of 0.2, which turns more Top tags into Suggestions. Each call is headed by
one line naming the endpoint, the Tagger, the Score cut-off and the Title, and its JSON is
indented:

<!-- readme-demo-example:start -->
```text
=== POST /suggest with the linear tagger at its Tuned cut-off: "How do I parse JSON in Python?"
{
  "tagger": "linear",
  "version": "v1.5.0",
  "score_cutoff": 0.45,
  "suggestions": [
    {
      "tag": "python",
      ...
```
<!-- readme-demo-example:end -->

A Tagger that is not loaded gets one "not loaded" line and the demo carries on; an API that is
not running gets one message saying how to start it, and a non-zero exit. The script takes the
base URL as its only argument, `http://127.0.0.1:8000` by default:
`scripts/demo_api.sh http://127.0.0.1:8080` targets a non-default port, for instance
`uv run so-tagger serve --port 8080`. It needs only `curl` and Python 3.

## Quickstart with the CLI

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if it is missing. From a
fresh clone:

```bash
uv sync                                   # .venv with the package and the dev tooling
uv run so-tagger prepare                  # raw CSV -> data/prepared/ (Questions with Supported tags)
uv run so-tagger split                    # -> data/splits/ (to reproduce the committed split, see docs/operations.md)
uv run so-tagger train                    # Linear tagger -> artifacts/linear/, a few seconds
uv run so-tagger suggest "How do I parse JSON in Python?"
uv run so-tagger evaluate                 # -> metrics/linear-test.json
```

```text
Score cut-off: 0.450, the Tuned cut-off
Tag     Score  Suggestion
python  1.000  yes
json    0.990  yes
xml     0.425  no
html    0.160  no
iphone  0.102  no
```

The Transformer tagger needs the `transformer` extra (CPU-only PyTorch and `transformers`, about
1 GB) and about 25 minutes of training on a laptop CPU:

```bash
uv sync --extra transformer
uv run so-tagger train --tagger transformer       # -> artifacts/transformer/
uv run so-tagger suggest --tagger transformer "How do I parse JSON in Python?"
```

`train` tunes the Tagger's Score cut-off on the validation split (its Tuned cut-off). `suggest`
lists the five Top tags (every Supported tag when there are fewer) with their Score and tells
which of them are Suggestions, those whose Score reaches the Score cut-off; the line above the
table states the Score cut-off applied. Choose another one in [0, 1] with `--score-cutoff`, as
with the API:

```bash
uv run so-tagger suggest --score-cutoff 0.4 "How do I parse JSON in Python?"
```

```text
Score cut-off: 0.400, chosen (the Tuned cut-off is 0.450)
Tag     Score  Suggestion
python  1.000  yes
json    0.990  yes
xml     0.425  yes
html    0.160  no
iphone  0.102  no
```

Add `--json` to `suggest` to get the same fields as the API's `POST /suggest` response
(`tagger`, `version`, `score_cutoff`, `suggestions` and `below_cutoff`), so a script can switch
between the command and the API. `evaluate` measures the Tagger at its Tuned cut-off on the
test split and writes a [metrics file](docs/metrics.md). Every command has `--help`, takes its
input and output locations as options and reads its settings (seed, Supported tag cut-off,
split ratios, hyperparameters) from the versioned [`config.toml`](config.toml).

## The API

`uv run so-tagger serve` (or `uv run --extra transformer so-tagger serve` for both Taggers)
starts the API locally on the Taggers in `artifacts/`; the Docker image serves both.

- **`POST /suggest`** takes a `title` (1 to 300 characters), an optional `tagger`, `linear`
  by default or `transformer`, and an optional `score_cutoff` in [0, 1]. Without a
  `score_cutoff`, the Tagger's Tuned cut-off applies. It returns the Tagger that answered, its
  `version` (the Release tag, or `dev` for a Tagger fresh from `train`), the `score_cutoff` it
  applied and the five Top tags (`tag`, `score`) in two lists: `suggestions`, those whose Score
  reaches the Score cut-off, and `below_cutoff`, the others. Both are ranked by descending Score,
  ties broken by Tag name. No Suggestion is forced, so `suggestions` may be empty; a Tagger with
  fewer than five Supported tags returns all of them.
- **422** for an empty or too long Title, an unknown `tagger`, or a `score_cutoff` outside
  [0, 1] or not a number; **503** for a Tagger that is not loaded.
- **`GET /taggers`** is the catalogue of the Taggers: it always answers 200 and lists every
  known Tagger kind, loaded or not, with its `kind`, display `name`, `description` (which one
  is the machine learning model and which the deep learning model) and `loaded`, then its
  `version`, `tuned_cutoff` and `n_supported_tags`, which are null when it is not loaded:

  ```json
  {"taggers": [
    {"kind": "linear", "name": "Linear tagger",
     "description": "TF-IDF and one-vs-rest logistic regression: the assignment's machine learning model.",
     "loaded": true, "version": "v1.3.0", "tuned_cutoff": 0.3, "n_supported_tags": 86},
    {"kind": "transformer", "name": "Transformer tagger",
     "description": "Fine-tuned DistilBERT: the assignment's deep learning model.",
     "loaded": false, "version": null, "tuned_cutoff": null, "n_supported_tags": null}
  ]}
  ```

- **`GET /health`** lists each Tagger with `loaded`, `version` and `n_supported_tags`; it
  answers 200 when the Linear tagger is loaded, 503 otherwise.

![Swagger UI page of the API with the POST /suggest operation expanded: an Examples dropdown set to
"Linear tagger, at its Tuned cut-off", the SuggestRequest schema of the request body with the
title field, the tagger field listing the enum values linear and transformer with linear as
default, and the optional score_cutoff field described as the minimum Score in [0, 1], then the
200 response example with below_cutoff, score_cutoff, suggestions, tagger and version, and the 422
and 503 responses](docs/images/screenshots/api-docs-suggest.png)

*`/docs` with `POST /suggest` expanded: pick a request example from the dropdown, set `tagger` to `linear` (default) or `transformer` and optionally `score_cutoff` in [0, 1]; the 200 example splits the Top tags into `suggestions` and `below_cutoff` at the applied `score_cutoff`.*

| `serve` option | Environment variable | Default |
| --- | --- | --- |
| `--host` | `SO_TAGGER_HOST` | `127.0.0.1` |
| `--port` | `SO_TAGGER_PORT` | `8000` |
| `--linear-dir` | `SO_TAGGER_LINEAR_DIR` | `artifacts/linear` |
| `--transformer-dir` | `SO_TAGGER_TRANSFORMER_DIR` | `artifacts/transformer` |
| `--torch-threads` | `SO_TAGGER_TORCH_THREADS` | `0` (PyTorch's default) |

A missing Tagger directory does not stop the server: that Tagger is reported as not loaded.
Each `POST /suggest` logs one JSON line with the Tagger, its version, the Title length, the
Score cut-off applied and whether it is the Tuned cut-off or the caller's choice
(`score_cutoff_origin`: `tuned` or `chosen`), the number of Suggestions and the latency; Titles
themselves are only logged at debug level.

## Training and releasing

Trained Taggers are not committed: they are published as GitHub Release assets, with their
metrics files ([ADR 0002](docs/adr/0002-github-releases-for-model-artifacts.md)). The
[CT workflow](.github/workflows/ct.yml) trains both Taggers on GitHub-hosted runners, gates each
one on its test micro-F1, publishes them together as one Release, and calls the
[CD workflow](.github/workflows/cd.yml), which builds, smoke-tests and pushes the images of that
Release to GHCR: the full API image (`vX.Y.Z`, `latest`), a light one serving only the Linear
tagger for hosts with 512 MB of memory (`vX.Y.Z-linear`, `latest-linear`, see
[operations](docs/operations.md#the-light-image)) and the demo image:

```bash
gh workflow run ct.yml -f version=1.2.0                  # train, gate, release v1.2.0, build its images
gh workflow run ct.yml -f version=1.2.0 -f dry_run=true  # everything except the Release and the image
gh run watch
```

The [pipeline workflow](.github/workflows/pipeline.yml) goes further back: it collects new
Questions, trains a Candidate on the grown dataset and compares it with the Production release.
By default it runs dry and writes nothing to the repository; a real run opens a pull request with
the grown data and stops at the verdict, without merging it yet
([operations](docs/operations.md#the-automated-pipeline)):

```bash
gh workflow run pipeline.yml -f n_questions=200                    # dry run
gh workflow run pipeline.yml -f n_questions=200 -f dry_run=false   # real run
```

A training run takes about 35 minutes, most of it the Transformer tagger's fine-tuning. The inputs, the
job graph, the quality-gate floors, how to read a failed run and the manual fallback are in
[docs/operations.md](docs/operations.md#training-and-releasing).

## Project layout

- The **Python package** `so_tagger` (in `src/`) holds the whole pipeline behind the
  `so-tagger` command: data preparation and the frozen split, the two Taggers behind one Tagger
  contract, the shared Suggestion policy, evaluation and the quality gate, Release packaging,
  the report tables and charts, and the HTTP API. A second command, `docs-screenshots`,
  regenerates the documentation screenshots.
- The **data** directory holds the raw dataset and the committed frozen split; trained Taggers
  go to `artifacts/` and metrics files to `metrics/`, neither committed.
- **`config.toml`** holds every setting of the pipeline, versioned with the code.
- The **tests** run on a small fixture dataset and a tiny randomly initialised DistilBERT, so
  they need no download.
- The **docs** directory holds the comparison report, the metrics file schema, the operations
  guide, the development guide and the architecture decision records; the **notebooks**
  directory holds the data exploration; **scripts** holds the generators of the charts and
  measurements that the docs embed, and the live demo of the API.
- The **Python package** also holds the **demo UI** (`so_tagger.demo`): a client of the API and
  the Streamlit page that renders its answers.
- The **Dockerfile** and **`Dockerfile.demo`** build the API image and the demo image;
  **`compose.yaml`** runs both; **`render.yaml`** deploys them on Render. The workflows in
  `.github/workflows/` are CI, CT (with its train and publish building blocks), the pipeline,
  CD and the Render deployment.

## Contributing

- **Every change starts from an issue** on the
  [issue tracker](https://github.com/thomas-hinton/stackoverflow-tag-prediction/issues).
- **Branches** are named `<type>/<issue-number>-<slug>`, e.g. `feat/7-linear-tagger`.
  Branches `pipeline/vX.Y.Z` are the automated pipeline's own and do not follow this rule;
  their pull requests come from a run, not from an issue.
- **Commits** and pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/)
  (`feat:`, `fix:`, `docs:`, `chore:`, ...).
- **One pull request per sub-issue**, following the
  [template](.github/pull_request_template.md); its description closes that issue with
  `Closes #N`.
- **CI must pass** (lint, format, strict types, tests) on a branch up to date with `main`.
- **Squash merge** only; head branches are deleted after merge.
- All repository content is written in English.

Running the checks, the data exploration and the documentation screenshots are covered in
[docs/development.md](docs/development.md).

## Documentation

- [Comparison report](docs/report.md): the two Taggers compared on the latest Release, the
  choices behind them, limitations and next steps.
- [Glossary](GLOSSARY.md): the domain language used in code, docs and issues.
- [Score cut-off tuning and the metrics file](docs/metrics.md).
- [Collecting Questions, training, releasing and serving](docs/operations.md) and
  [development](docs/development.md).
- Architecture decisions:
  - [ADR 0001: DistilBERT fine-tuned on CPU](docs/adr/0001-distilbert-fine-tuned-on-cpu.md)
  - [ADR 0002: GitHub Releases for model artifacts](docs/adr/0002-github-releases-for-model-artifacts.md)
  - [ADR 0003: Supported tag frequency cut-off](docs/adr/0003-supported-tag-frequency-cutoff.md)
  - [ADR 0004: Iteratively stratified frozen split](docs/adr/0004-iteratively-stratified-frozen-split.md)
  - [ADR 0005: Split frozen per Release](docs/adr/0005-split-frozen-per-release.md)
  - [ADR 0006: Continuous collection and Candidate comparison](docs/adr/0006-continuous-collection-and-candidate-comparison.md)
  - [ADR 0007: Caller-chosen Score cut-off with no minimum when serving](docs/adr/0007-caller-chosen-score-cutoff-with-no-minimum.md)
  - [ADR 0008: Append-only split](docs/adr/0008-append-only-split.md)
- [Spec issue #2](https://github.com/thomas-hinton/stackoverflow-tag-prediction/issues/2): the
  full scope of the project.
