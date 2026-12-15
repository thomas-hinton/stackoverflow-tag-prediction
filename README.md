# StackOverflow Tag Prediction

[![CI](https://github.com/thomas-hinton/stackoverflow-tag-prediction/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/thomas-hinton/stackoverflow-tag-prediction/actions/workflows/ci.yml)
[![Latest Release](https://img.shields.io/github/v/release/thomas-hinton/stackoverflow-tag-prediction?label=release)](https://github.com/thomas-hinton/stackoverflow-tag-prediction/releases/latest)
[![GHCR image](https://img.shields.io/badge/image-ghcr.io-2496ED?logo=docker&logoColor=white)](https://github.com/thomas-hinton/stackoverflow-tag-prediction/pkgs/container/stackoverflow-tag-prediction)

Given the Title of a StackOverflow Question, this project returns a ranked list of up to five
Tags, each with its Score (the estimated probability that the Tag applies). Two Taggers are
trained on historical tagged Questions and served side by side: the **Linear tagger** (TF-IDF
and one-vs-rest logistic regression) is the assignment's **machine learning model**, and the
**Transformer tagger** (DistilBERT fine-tuned on CPU) is its **deep learning model**. They are
trained, gated on quality and released by GitHub Actions, served by an HTTP API in a Docker
image, and shown in a small web [demo](#demo). The [comparison report](docs/report.md) compares
them and justifies every choice.

## Quickstart with Docker

On a machine with only Docker, from a clone of the repository (or with just
[`compose.yaml`](compose.yaml)):

```bash
docker compose up        # pulls ghcr.io/thomas-hinton/stackoverflow-tag-prediction:latest
```

In another terminal:

```bash
curl -s -X POST http://127.0.0.1:8000/suggest \
  -H 'Content-Type: application/json' \
  -d '{"title": "How do I parse JSON in Python?"}'
```

```json
{"tagger":"linear","version":"v1.0.0","suggestions":[{"tag":"python","score":0.9997604176231566},{"tag":"json","score":0.990281053219304}]}
```

Add `"tagger": "transformer"` to the body to ask the Transformer tagger. The interactive API
documentation is at <http://127.0.0.1:8000/docs>. `SO_TAGGER_IMAGE_TAG=v1.0.0 docker compose up`
pins a Release; the other settings, the image's measurements and how to build it yourself are
in [docs/operations.md](docs/operations.md#running-the-image).

## Live demo

To show the API working in a terminal, start it in a first terminal, then run the demo script
in a second one:

```bash
docker compose up
scripts/demo_api.sh
```

The script prints `GET /health` (which Taggers are loaded, their Release version and their
number of Supported tags), then asks `POST /suggest` the Linear tagger and the Transformer tagger
for the same three Titles: a clear one (a technology is named), an ambiguous one and an
off-topic one. Each call is headed by one line naming the endpoint, the Tagger and the Title,
and its JSON is indented:

```text
=== POST /suggest with the linear tagger: "How do I parse JSON in Python?"
{
  "tagger": "linear",
  "version": "v1.0.0",
  "suggestions": [
    {
      "tag": "python",
      ...
```

A Tagger that is not loaded gets one "not loaded" line and the demo carries on; an API that is
not running gets one message saying how to start it, and a non-zero exit. The script takes the
base URL as its only argument, `http://127.0.0.1:8000` by default:
`scripts/demo_api.sh http://127.0.0.1:8080` targets a non-default port, for instance
`uv run so-tagger serve --port 8080`. It needs only `curl` and Python 3.

## Demo

A small web page shows the Taggers without a terminal: type a Title, or click one of the example
Titles (a clear one, an ambiguous one, an off-topic one), pick the **Linear** tagger, the
**Transformer** tagger or **Both** side by side, and see each Suggestion list with its Scores and
the version that answered. It is a [Streamlit](https://streamlit.io/) app and a thin client of
the API: it only calls `GET /health` and `POST /suggest`, and never loads a Tagger itself.

![Streamlit demo page titled StackOverflow Tag Suggestions: the three example Titles as pills with
the clear one selected, the Title field filled with "How do I parse JSON in Python?", the Tagger
choice set to Both, then two columns: the Linear tagger with its served version dev and the Tag
python at a 94% Score bar, and the Transformer tagger with a notice that it is not available on
this deployment, above a footer linking the repository and the comparison
report](docs/images/screenshots/demo-both.png)

*The **Both** view after clicking the clear example: each column is one Tagger's Suggestions with its served version; here the Transformer tagger is not deployed, so its column says so instead.*

With the API running (`docker compose up` or `uv run so-tagger serve`), start it from a clone:

```bash
uv run --extra demo so-tagger demo                 # opens http://127.0.0.1:8501
uv run --extra demo so-tagger demo --api-url http://127.0.0.1:8080 --port 8502
```

`docker compose up` also starts it, as a second service `demo` at <http://127.0.0.1:8501>
(`SO_TAGGER_DEMO_PORT` changes the host port), from the demo image published on GHCR with each
Release. Until a Release publishes that image, build both images locally instead:
`RELEASE_TAG=v1.0.0 docker compose -f compose.yaml -f compose.build.yaml up --build`.

A Tagger the API has not loaded is shown as "not available on this deployment", and **Both**
still shows the other one. An invalid Title, an API that is not running or still waking up get a
short message, never a stack trace. A hosted API on a free plan can take up to a minute to wake
up: the demo waits that long.

| `demo` option | Environment variable | Default |
| --- | --- | --- |
| `--api-url` | `SO_TAGGER_API_URL` | `http://127.0.0.1:8000` |
| `--host` | `SO_TAGGER_DEMO_HOST` | `127.0.0.1` |
| `--port` | `SO_TAGGER_DEMO_PORT` | `8501` |
| `--headless` | `SO_TAGGER_DEMO_HEADLESS` | off: a browser tab opens on start |

Without the `demo` extra, `so-tagger demo` prints the command that installs it and exits with
code 1.

## Quickstart with the CLI

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if it is missing. From a
fresh clone:

```bash
uv sync                                   # .venv with the package and the dev tooling
uv run so-tagger prepare                  # raw CSV -> data/prepared/ (Questions with Supported tags)
uv run so-tagger split                    # -> data/splits/ (the committed frozen split, byte for byte)
uv run so-tagger train                    # Linear tagger -> artifacts/linear/, a few seconds
uv run so-tagger suggest "How do I parse JSON in Python?"
uv run so-tagger evaluate                 # -> metrics/linear-test.json
```

```text
Tag     Score
python  1.000
json    0.990
```

The Transformer tagger needs the `transformer` extra (CPU-only PyTorch and `transformers`, about
1 GB) and about 25 minutes of training on a laptop CPU:

```bash
uv sync --extra transformer
uv run so-tagger train --tagger transformer       # -> artifacts/transformer/
uv run so-tagger suggest --tagger transformer "How do I parse JSON in Python?"
```

`train` tunes the Tagger's Score cut-off on the validation split; `evaluate` measures it on the
test split and writes a [metrics file](docs/metrics.md). Every command has `--help`, takes its
input and output locations as options and reads its settings (seed, Supported tag cut-off,
split ratios, hyperparameters) from the versioned [`config.toml`](config.toml). Add `--json` to
`suggest` for machine-readable output.

## The API

`uv run so-tagger serve` (or `uv run --extra transformer so-tagger serve` for both Taggers)
starts the API locally on the Taggers in `artifacts/`; the Docker image serves both.

- **`POST /suggest`** takes a `title` (1 to 300 characters) and an optional `tagger`, `linear`
  by default or `transformer`. It returns the Tagger that answered, its `version` (the Release
  tag, or `dev` for a Tagger fresh from `train`) and 1 to 5 `suggestions` (`tag`, `score`) by
  descending Score.
- **422** for an empty or too long Title or an unknown `tagger`; **503** for a Tagger that is
  not loaded.
- **`GET /health`** lists each Tagger with `loaded`, `version` and `n_supported_tags`; it
  answers 200 when the Linear tagger is loaded, 503 otherwise.

![Swagger UI page of the API with the POST /suggest operation expanded: the SuggestRequest schema
of the request body, whose tagger field lists the enum values linear and transformer with linear
as default, then the 200, 422 and 503 responses with their JSON
examples](docs/images/screenshots/api-docs-suggest.png)

*`/docs` with `POST /suggest` expanded: the request body schema shows `tagger` accepts `linear` (default) or `transformer`, then each response with its example.*

| `serve` option | Environment variable | Default |
| --- | --- | --- |
| `--host` | `SO_TAGGER_HOST` | `127.0.0.1` |
| `--port` | `SO_TAGGER_PORT` | `8000` |
| `--linear-dir` | `SO_TAGGER_LINEAR_DIR` | `artifacts/linear` |
| `--transformer-dir` | `SO_TAGGER_TRANSFORMER_DIR` | `artifacts/transformer` |
| `--torch-threads` | `SO_TAGGER_TORCH_THREADS` | `0` (PyTorch's default) |

A missing Tagger directory does not stop the server: that Tagger is reported as not loaded.
Each `POST /suggest` logs one JSON line with the Tagger, its version, the Title length, the
number of Suggestions and the latency; Titles themselves are only logged at debug level.

## Training and releasing

Trained Taggers are not committed: they are published as GitHub Release assets, with their
metrics files ([ADR 0002](docs/adr/0002-github-releases-for-model-artifacts.md)). The
[CT workflow](.github/workflows/ct.yml) trains both Taggers on GitHub-hosted runners, gates each
one on its test micro-F1, publishes them together as one Release, and calls the
[CD workflow](.github/workflows/cd.yml), which builds, smoke-tests and pushes the image of that
Release to GHCR:

```bash
gh workflow run ct.yml -f version=1.1.0                  # train, gate, release v1.1.0, build its image
gh workflow run ct.yml -f version=1.1.0 -f dry_run=true  # everything except the Release and the image
gh run watch
```

A run takes about 35 minutes, most of it the Transformer tagger's fine-tuning. The inputs, the
job graph, the quality-gate floors, how to read a failed run and the manual fallback are in
[docs/operations.md](docs/operations.md#training-and-releasing).

## Project layout

- The **Python package** `so_tagger` (in `src/`) holds the whole pipeline behind the
  `so-tagger` command: data preparation and the frozen split, the two Taggers behind one Tagger
  contract, the shared Suggestion policy, evaluation and the quality gate, Release packaging,
  the report tables and charts, the HTTP API and the Streamlit demo. A second command, `docs-screenshots`,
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
- The **Dockerfile** and **`compose.yaml`** build and run the API image, and
  **`demo.Dockerfile`** the demo image; the three workflows in `.github/workflows/` are CI, CT
  and CD.

## Contributing

- **Every change starts from an issue** on the
  [issue tracker](https://github.com/thomas-hinton/stackoverflow-tag-prediction/issues).
- **Branches** are named `<type>/<issue-number>-<slug>`, e.g. `feat/7-linear-tagger`.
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

- [Comparison report](docs/report.md): the two Taggers compared on the v1.0.0 Release, the
  choices behind them, limitations and next steps.
- [Glossary](GLOSSARY.md): the domain language used in code, docs and issues.
- [Score cut-off tuning and the metrics file](docs/metrics.md).
- [Training, releasing and serving](docs/operations.md) and [development](docs/development.md).
- Architecture decisions:
  - [ADR 0001: DistilBERT fine-tuned on CPU](docs/adr/0001-distilbert-fine-tuned-on-cpu.md)
  - [ADR 0002: GitHub Releases for model artifacts](docs/adr/0002-github-releases-for-model-artifacts.md)
  - [ADR 0003: Supported tag frequency cut-off](docs/adr/0003-supported-tag-frequency-cutoff.md)
  - [ADR 0004: Iteratively stratified frozen split](docs/adr/0004-iteratively-stratified-frozen-split.md)
- [Spec issue #2](https://github.com/thomas-hinton/stackoverflow-tag-prediction/issues/2): the
  full scope of the project.
