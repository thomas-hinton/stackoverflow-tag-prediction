# Collecting, training, releasing and serving

How the raw dataset grows with Questions from the StackExchange API, how the Taggers are
trained, gated and released by the CT workflow, how a Release becomes the Docker images on GHCR
(the full API, the light API and the demo UI), how to run them, and how to deploy the demo on
Render. The [README](../README.md) has the
quickstarts; this page has the details.

## Running the image

`SO_TAGGER_IMAGE_TAG=v1.1.0 docker compose up` runs a given Release instead of the latest one;
the demo image exists from v1.1.0, so for an older Release start the API alone with
`docker compose up api`. `SO_TAGGER_PORT` changes the port on the host, and `SO_TAGGER_TORCH_THREADS` caps the CPU
threads of the Transformer tagger. The service restarts unless stopped, and Docker marks it
healthy once `GET /health` returns 200.

Each `POST /suggest` writes one JSON line to the container's output, such as:

```json
{"event": "suggest", "tagger": "linear", "version": "v1.3.0", "title_length": 30, "score_cutoff": 0.3, "score_cutoff_origin": "chosen", "n_suggestions": 2, "latency_ms": 1.92}
```

`score_cutoff` is the Score cut-off applied and `score_cutoff_origin` says where it came from:
`tuned` when the request chose none and the Tagger's Tuned cut-off applied, `chosen` when the
request sent a `score_cutoff`. `n_suggestions` counts the Top tags that reached it, so `0`
means an empty Suggestion list. A request for a Tagger that is not loaded logs `null` for the
version, the Score cut-off and the number of Suggestions. Titles are only logged at debug level.

Measured on an image built locally from the `v0.3.0` Tagger archives (Docker 29, WSL 2 on a
laptop CPU), with the network disabled (`--network none`):

| Measure | Value |
| --- | --- |
| Image size | 1.53 GB uncompressed, about 0.6 GB to download |
| Memory at idle, both Taggers loaded | about 360 MiB |
| Memory under load (16 concurrent clients, both Taggers) | about 400 MiB |
| Cold start (`docker run` to `/health` answering 200) | about 7.4 s |
| Latency per request, alone | about 20 ms (Linear), about 25 ms (Transformer) |

The `v1.0.0` image pulled from GHCR has the same size (1.53 GB unpacked, 0.61 GB to download)
and used about 420 MiB after 200 sequential requests to each Tagger; its latency is measured in
section 6 of the [comparison report](report.md#latency-and-footprint).

The recommended memory limit is **1 GiB**: [`compose.yaml`](../compose.yaml) sets it, leaving room
for longer Titles and bursts. PyTorch accounts for most of the image (about 0.8 GB of the
1.11 GB virtual environment), the Transformer tagger for 0.28 GB.

To build the image yourself from a Release instead of pulling it:

```bash
RELEASE_TAG=v0.3.0 docker compose -f compose.yaml -f compose.build.yaml up --build
# or, without Compose:
docker build --build-arg RELEASE_TAG=v0.3.0 -t so-tagger:v0.3.0 .
```

The [`Dockerfile`](../Dockerfile) is a multi-stage build on a slim Python 3.12 base. It installs the
runtime dependencies with the `transformer` extra (`uv sync --frozen --no-dev --extra
transformer`), whose PyTorch comes from the CPU wheel index only, and drops the third-party test
suites and torch's C++ headers. It downloads both Tagger archives of the Release given by
`RELEASE_TAG` at build time, and the build fails with the missing URL when the Release lacks
one. The final stage holds no build tool, no cache, no test and no notebook. The image sets the
Hugging Face offline variables (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`), so the container
never reaches the network at runtime, and runs `so-tagger serve` as a non-root user on port
8000. It carries a `HEALTHCHECK` on `/health` and OCI labels for the source repository, the
Release version and the commit.

## The light image

The same Dockerfile builds two variants of the API image, selected by the `TAGGERS` build
argument:

| Variant | Build argument | Tags on GHCR | Taggers | Use it |
| --- | --- | --- | --- | --- |
| Full (default) | `TAGGERS=both`, or none | `vX.Y.Z`, `latest` | Linear and Transformer | Wherever 1 GiB of memory is available: `docker compose up`, a server, a paid instance. |
| Light | `TAGGERS=linear` | `vX.Y.Z-linear`, `latest-linear` | Linear only | On a small host, such as a free [Render](https://render.com/pricing) instance (512 MB of memory), or wherever the Transformer tagger is not needed. |

Both variants are pushed to the same GHCR package,
`ghcr.io/thomas-hinton/stackoverflow-tag-prediction`. The light image installs neither the
`transformer` extra nor PyTorch (the build fails if torch or transformers slips in) and downloads
only `linear-tagger.tar.gz` from the Release. Its API is unchanged: `GET /health` answers 200
with the Linear tagger loaded and the Transformer tagger reported as not loaded, and
`POST /suggest` answers 503 for the Transformer tagger, as for any Tagger that is missing. Any
other value of `TAGGERS` fails the build with `TAGGERS must be 'both' or 'linear'`.

```bash
docker run --rm -p 8000:8000 ghcr.io/thomas-hinton/stackoverflow-tag-prediction:latest-linear
# or, built locally:
docker build --build-arg RELEASE_TAG=v1.1.0 --build-arg TAGGERS=linear -t so-tagger:v1.1.0-linear .
```

Measured on the light image built locally from the `v1.1.0` Tagger archives, on the same
machine as the full image above; the full image's column repeats the figures of the previous
section (sizes checked again on the `v1.1.0` image):

| Measure | Light image | Full image |
| --- | --- | --- |
| Image size, unpacked | 0.39 GB | 1.53 GB |
| Image size, to download (compressed layers) | about 0.13 GB | about 0.61 GB |
| Memory at idle, Linear tagger loaded | about 128 MiB | about 360 MiB (both Taggers) |
| Memory after 200 sequential requests | about 129 MiB | about 420 MiB |
| Memory peak, 16 concurrent clients, 3,200 requests | about 137 MiB | about 400 MiB |
| Cold start (`docker run` to `/health` answering 200) | about 6 s | about 7.4 s |
| Latency per request, alone (Linear) | about 20 ms | about 20 ms |

The light image fits **Render's free plan**: its memory stays under 140 MiB, which leaves
more than 370 MB of headroom under the 512 MB limit. The full image does not fit there, since
its memory at idle alone is about 360 MiB and PyTorch needs more headroom for bursts.

## The demo image

[`compose.yaml`](../compose.yaml) runs a second service, `demo`: the Streamlit demo UI, a thin
client of the API that calls only `GET /taggers` and `POST /suggest`. It starts once `api` is
healthy, reaches it by service name (`SO_TAGGER_API_URL=http://api:8000`) and is published on
<http://127.0.0.1:8501>; `SO_TAGGER_DEMO_PORT` changes the host port. Its image is
`ghcr.io/thomas-hinton/stackoverflow-tag-prediction-demo`, tagged like the API image, so
`SO_TAGGER_IMAGE_TAG` pins both. The local build override builds it too, from the checkout:

```bash
RELEASE_TAG=v1.0.0 docker compose -f compose.yaml -f compose.build.yaml up --build
# or, without Compose:
docker build -f Dockerfile.demo -t so-tagger-demo .
docker run -p 8501:8501 -e SO_TAGGER_API_URL=http://host.docker.internal:8000 so-tagger-demo
```

[`Dockerfile.demo`](../Dockerfile.demo) installs the package with the `demo` extra only
(`uv sync --frozen --no-dev --extra demo`): Streamlit and httpx, and no Tagger, no PyTorch (the
build fails if torch slips in). Conversely, the CD workflow checks that Streamlit is absent from
the API image. The demo image runs `so-tagger demo` as a non-root user (uid 10001) and reads:

| Variable | Default in the image | Meaning |
| --- | --- | --- |
| `SO_TAGGER_API_URL` | `http://api:8000` | Base URL of the API the demo calls |
| `SO_TAGGER_DEMO_PORT` | `8501` | Port Streamlit listens on |
| `SO_TAGGER_DEMO_HOST` | `0.0.0.0` | Interface Streamlit listens on |

Its `HEALTHCHECK` polls Streamlit's own endpoint, `/_stcore/health`, which answers 200 once the
server is up, whether the API is or not: the page itself reports an API that is down. Requests
to the API wait up to a minute, so that a free hosted API can wake up; the page says so while
it waits. The image is about 0.96 GB uncompressed, mostly Streamlit's own dependencies (pyarrow,
pandas) and the package's (scikit-learn, scipy); Compose caps its memory at 512 MiB.

## Deploying on Render

[Render](https://render.com) hosts the demo for free: the light API image and the demo image
run as two web services, pulled from GHCR as they are (nothing is built on Render). The
[`render.yaml`](../render.yaml) Blueprint at the repository root declares them, so deploying
takes a few clicks; the deploy hooks that keep it up to date are the only secrets
(step 7). The project's own deployment, made by following this guide,
is live at <https://so-tagger-demo.onrender.com> (API: <https://so-tagger-api.onrender.com>).

<!-- operations-production-release:start -->
Production release: **[v1.3.0](https://github.com/thomas-hinton/stackoverflow-tag-prediction/releases/tag/v1.3.0)**, the latest published Release. Render serves it once both services have been redeployed; `curl -s https://so-tagger-api.onrender.com/health` shows the version the API actually serves.
<!-- operations-production-release:end -->

| Service | Image | Health check | Port |
| --- | --- | --- | --- |
| `so-tagger-api` | `ghcr.io/thomas-hinton/stackoverflow-tag-prediction:latest-linear` | `/health` | 8000 |
| `so-tagger-demo` | `ghcr.io/thomas-hinton/stackoverflow-tag-prediction-demo:latest` | `/_stcore/health` | 8501 |

Both are on the **free** plan (0.1 CPU, 512 MB of memory), in the **Frankfurt** region. Each
key of the Blueprint was checked against Render's documentation:
[Blueprint specification](https://render.com/docs/blueprint-spec),
[deploying a prebuilt image](https://render.com/docs/deploying-an-image),
[web services and port binding](https://render.com/docs/web-services),
[health checks](https://render.com/docs/health-checks) and
[free instances](https://render.com/docs/free). Two choices follow from those pages:

- **Port.** Render routes a web service's traffic to the port in its `PORT` variable (10000
  unless set). The Blueprint sets `PORT` to the port each image listens on, and sets the
  image's own variable (`SO_TAGGER_PORT`, `SO_TAGGER_DEMO_PORT`) to the same value, so the two
  cannot disagree.
- **The demo's API URL.** The demo must call the API's **public** URL
  (`https://….onrender.com`): a free service cannot receive private network traffic, and a
  Blueprint can reference another service's private host and port only, never its public URL.
  `SO_TAGGER_API_URL` is therefore declared with `sync: false`, and Render asks for its value
  when the Blueprint is created (and only then).

`tests/test_render_blueprint.py` checks the Blueprint against the images: the service names,
the image names and tags, and the ports and health check paths read from each Dockerfile.

### 1. Prerequisites

- **A Release with the light API image.** The light image is built from v1.2.0 onwards. Its CD run must be green, with the `light image` job having pushed
  `:latest-linear` (the run's summary lists the published tags).
- **Both GHCR packages public.** Render pulls them without credentials. Open
  [the API package](https://github.com/thomas-hinton/stackoverflow-tag-prediction/pkgs/container/stackoverflow-tag-prediction)
  and [the demo package](https://github.com/thomas-hinton/stackoverflow-tag-prediction/pkgs/container/stackoverflow-tag-prediction-demo)
  while signed out (or in a private window): a page that opens means the package is public. To
  change it, the owner opens the package, **Package settings > Danger Zone > Change
  visibility > Public**. From a terminal, without being logged in to ghcr.io:

  ```bash
  docker manifest inspect ghcr.io/thomas-hinton/stackoverflow-tag-prediction:latest-linear > /dev/null && echo public
  docker manifest inspect ghcr.io/thomas-hinton/stackoverflow-tag-prediction-demo:latest > /dev/null && echo public
  ```

### 2. Create a Render account

Sign up at <https://dashboard.render.com/register> with **GitHub** (free, no card needed for
free services). When Render asks for access to your repositories, grant it to
`stackoverflow-tag-prediction` (or to all repositories). A public repository can also be pasted
by URL later.

### 3. Create the Blueprint

1. In the dashboard, **New > Blueprint**.
2. Pick the `stackoverflow-tag-prediction` repository and the `main` branch. Render finds
   `render.yaml` at the root; give the Blueprint a name, such as `so-tagger`.
3. Review the two services Render will create, `so-tagger-api` and `so-tagger-demo`, both
   **Free**, in Frankfurt.
4. Render asks for the one value left to fill in, `SO_TAGGER_API_URL` on `so-tagger-demo`.
   Enter the API's expected public URL, `https://so-tagger-api.onrender.com` (no trailing
   slash). If that subdomain is already taken, Render gives the API another one: step 4 says
   how to check and fix it.
5. **Deploy Blueprint**.

### 4. Wait for both services to go live

Each service's page in the dashboard shows its status: **Deploy in progress**, then **Live**
once its health check answers with a 2xx or 3xx status (`/health` answers 200). Pulling the
images and starting them takes a few minutes.

- **Logs** (left menu of the service) streams the container's output: the API logs
  `Loaded the linear Tagger from /app/taggers/linear.`, a warning that the Transformer tagger is
  not loaded (expected with the light image), then Uvicorn listening on port 8000; the demo logs
  Streamlit's start.
- **Events** lists each deploy and why it failed, if it did.
- The service's URL is shown under its name. Copy the API's: if it is not
  `https://so-tagger-api.onrender.com`, open `so-tagger-demo` > **Environment**, set
  `SO_TAGGER_API_URL` to the real URL, save, and let Render redeploy the demo.

Check the API on its own:

```bash
curl -s https://so-tagger-api.onrender.com/health
```

The answer shows the Linear tagger loaded, with the Release's version, and the Transformer
tagger not loaded. Then ask for Suggestions, at the Tuned cut-off and at a chosen Score cut-off:

```bash
curl -s -X POST https://so-tagger-api.onrender.com/suggest \
  -H 'Content-Type: application/json' -d '{"title": "How do I parse JSON in Python?"}'
curl -s -X POST https://so-tagger-api.onrender.com/suggest \
  -H 'Content-Type: application/json' \
  -d '{"title": "How do I parse JSON in Python?", "score_cutoff": 0.3}'
```

Each answer gives the `score_cutoff` it applied (the Linear tagger's Tuned cut-off for the
first, `0.3` for the second), the `suggestions` that reach it and the other Top tags in
`below_cutoff`: five Top tags in all.

### 5. Check the deployment

Open the demo's URL (such as `https://so-tagger-demo.onrender.com`):

1. The status line under the title names the API URL, the Linear tagger's version, and
   "Transformer tagger: not available".
2. Click an example Title, keep the **Linear** tagger and **Suggest Tags**: Suggestions with
   their Scores appear.
3. Pick **Both**: the Linear tagger still answers, and the Transformer tagger column says
   "The Transformer tagger is not available on this deployment.", since the light image does
   not serve it.

### 6. Free-plan behaviour

- A free web service **spins down after 15 minutes** without inbound traffic, and takes
  **about a minute** to wake up on the next request. Render shows a loading page while the demo
  wakes; once the page is up, its first request may wake the API too: the demo waits up to a
  minute and shows "A free hosted API may take up to a minute to wake up." in the meantime. If it
  still reports the API as unreachable, try again a minute later.
- A workspace gets **750 free instance hours** a month. Spun-down services use none; if they run
  out, Render suspends the free services until the next month.
- Render may restart a free service at any time. Neither service keeps any state, so nothing is
  lost.

### 7. Updating

A new Release moves `latest-linear` and `latest` on GHCR, but an image-backed service **never
redeploys on its own** when its tag moves. The
[`deploy-render.yml`](../.github/workflows/deploy-render.yml) workflow does it: it calls each
service's **deploy hook** (the API first, then the demo), waits until the public API's
`/health` reports the Release's version for the Linear tagger (for up to 10 minutes, since a
free service may be asleep), then checks that the demo answers on `/_stcore/health`. Its
summary names the Release, the image deployed on each service, the version observed and how
long it took. It builds nothing: the images are those CD pushed.

Each hook is asked to deploy the Release's own tag (`vX.Y.Z-linear` for the API, `vX.Y.Z` for
the demo) through Render's `imgURL` parameter, so an older Release can be redeployed as well.
That choice holds for that deploy only: the services' settings keep the `latest` tags, which a
deploy started from the dashboard uses.

**Set up the deploy hooks, once.** A deploy hook URL is a **credential**: anyone who holds it
can redeploy the service. Never paste it in an issue, a commit or a log; if one leaks, click
**Regenerate hook** in the same place and store the new URL.

1. In the Render dashboard, open `so-tagger-api` > **Settings** > **Deploy** > **Deploy
   Hook**, and copy the URL (`https://api.render.com/deploy/srv-…?key=…`).
2. Store it as the `RENDER_API_DEPLOY_HOOK` repository secret: **Settings → Secrets and
   variables → Actions → New repository secret**, or `gh secret set RENDER_API_DEPLOY_HOOK`
   and paste the URL when asked (it then stays out of the shell history).
3. Do the same for `so-tagger-demo`, as the `RENDER_DEMO_DEPLOY_HOOK` secret
   (`gh secret set RENDER_DEMO_DEPLOY_HOOK`).

**Deploy a Release by hand**, for example to recover from a failed deployment: **Actions >
Deploy to Render > Run workflow**, with the Release tag (such as `v1.3.0`), or

```bash
gh workflow run deploy-render.yml -f release_tag=v1.3.0
```

Other workflows can call it through `workflow_call` with the same input, once CD has pushed
the Release's images.

**When it fails**, Render keeps the previous version online: the demo stays up, on the version
it served before. The error names what went wrong:

- *The `RENDER_…_DEPLOY_HOOK` repository secret is not set*: nothing was called. Add the
  secret as above and run the workflow again.
- *Render refused the … deploy hook (HTTP …)*: 401 or 404, the hook was regenerated or
  mistyped: store it again. 400, the image does not belong to the service: check that the
  service's image is the one in `render.yaml`. 409, the service is suspended (see the table
  below).
- *`/health` still reports …, not vX.Y.Z*: the deploy did not go live in time. Open the
  service's **Events** and **Logs**: a deploy still in progress can be waited for, and the
  workflow run again; a failed deploy is diagnosed with the table below.
- *The API already serves vX.Y.Z* (a warning): `/health` shows the version, not when the
  instance started, so the run cannot tell the new deploy from the old instance. Check that the
  deploy is **Live** in the service's **Events**.

When the Blueprint's auto sync is on (the default), Render applies changes to `render.yaml` on
`main` to the services; a `sync: false` value is never asked again, so change it in
**Environment**.

### 8. Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Deploy fails with "No open ports detected" or a port scan timeout | `PORT` and the image's port variable disagree, or one was edited in **Environment**. Set both back to 8000 (API) or 8501 (demo), as in `render.yaml`. |
| Deploy fails while pulling the image (unauthorized, or not found) | The GHCR package is private, or the tag does not exist yet (`latest-linear` needs v1.2.0 or later). See step 1. |
| Health check failing; the deploy is cancelled after 15 minutes | Read **Logs**. For the API, a missing Linear tagger is logged as a warning at start, and `/health` then answers 503 for as long as the service runs; a broken Tagger stops the process with an error before the server listens. Either way the image is not a light image built from a Release: check the tag. For the demo, `/_stcore/health` fails only if Streamlit did not start. |
| The demo says the API at `…` cannot be reached | `SO_TAGGER_API_URL` is wrong (it must be the API's `https://….onrender.com` URL, without a path), or the API is not live, or it is still waking up. Check `curl https://<api>/health`, fix the variable in **Environment**, or try again a minute later. |
| Both services suspended | The workspace used its 750 free hours: they come back at the start of the next month. |

## Releases

Trained Taggers are published as GitHub Release assets, not committed
([ADR 0002](adr/0002-github-releases-for-model-artifacts.md)). Publishing a Release
builds, smoke-tests and pushes its Docker image.

```mermaid
flowchart TD
    taggerDir["Tagger directories<br/>artifacts/linear/<br/>artifacts/transformer/"] -->|"so-tagger package"| assets["Release assets<br/>linear-tagger.tar.gz, linear-metrics.json<br/>transformer-tagger.tar.gz, transformer-metrics.json"]
    assets -->|"gh release create"| release["Release vX.Y.Z"]
    subgraph cdWorkflow ["CD workflow"]
        build["Build image<br/>RELEASE_TAG=vX.Y.Z"] --> smoke["Smoke test<br/>/health lists both Taggers<br/>POST /suggest with each"]
        smoke --> push["Push to GHCR<br/>vX.Y.Z and latest"]
        buildLight["Build light image<br/>TAGGERS=linear"] --> smokeLight["Smoke test<br/>/health: Linear loaded only<br/>Transformer: 503"]
        smokeLight --> pushLight["Push to GHCR<br/>vX.Y.Z-linear and latest-linear"]
    end
    release --> onRelease(["release: published"])
    onRelease --> build
    onRelease --> buildLight
    onDispatch(["workflow_dispatch"]) --> build
    onDispatch --> buildLight
    onCall(["workflow_call<br/>(training workflow)"]) --> build
    onCall --> buildLight
    release -. "both Tagger archives downloaded at build time" .-> build
    release -. "Linear tagger archive only" .-> buildLight
    push --> up["docker compose up<br/>serves Suggestions"]
```

*Look at the dashed arrows: no image contains a Tagger from the repository; whichever of the
three triggers starts the CD workflow (each starts both builds; the demo image is left out),
the full build downloads both Tagger archives from the Release, the light build only the
Linear one.*

### Release asset convention

- Release tags follow semantic versioning: `vMAJOR.MINOR.PATCH` (e.g. `v0.1.0`).
- For each Tagger kind it carries, a Release has two assets:
  - `<kind>-tagger.tar.gz`: the Tagger directory, its files at the archive root;
  - `<kind>-metrics.json`: the [metrics file](metrics.md) of that Tagger on the test split.

  The full Docker image needs both `linear-tagger.tar.gz` and `transformer-tagger.tar.gz`; the
  [light image](#the-light-image) needs only `linear-tagger.tar.gz`.

`package` builds these assets from a Tagger directory. It writes the Release tag into the
archived `metadata.json` as the Tagger's `version`, which `/health` and `/suggest` report; the
Tagger directory itself is left untouched.

```bash
uv run so-tagger package --release-tag v0.3.0 --metrics metrics/linear-test.json
# -> dist/linear-tagger.tar.gz and dist/linear-metrics.json
uv run --extra transformer so-tagger package --release-tag v0.3.0 --tagger transformer \
  --metrics metrics/transformer-test.json
# -> dist/transformer-tagger.tar.gz and dist/transformer-metrics.json
```

### Continuous delivery

The [CD workflow](../.github/workflows/cd.yml) builds the image of a Release, starts it, checks
that `/health` answers 200 and lists both Taggers as loaded with the Release tag, and that
`POST /suggest` returns five Top tags and the Score cut-off it applied from each Tagger, then pushes
`ghcr.io/thomas-hinton/stackoverflow-tag-prediction` with the tags `vX.Y.Z` and `latest`. A
second job builds the [light image](#the-light-image) from the same Release's code with
`TAGGERS=linear`, checks that `/health` answers 200 with the Linear tagger loaded at the
Release tag and the Transformer tagger not loaded, that `POST /suggest` answers for the Linear
tagger and 503 for the Transformer tagger, that it runs as the non-root user and holds neither
PyTorch, transformers nor Streamlit, then pushes it to the same package with the tags
`vX.Y.Z-linear` and `latest-linear`. A third job builds the [demo image](#the-demo-image) from
the same Release's code, checks that it
starts (`/_stcore/health` answers 200), runs as a non-root user and holds no PyTorch, then pushes
`ghcr.io/thomas-hinton/stackoverflow-tag-prediction-demo` with the same tags.

Every job pushes with the repository's `GITHUB_TOKEN`, and every image carries an
`org.opencontainers.image.source` label that points at the repository. Each GHCR package is
therefore linked to the repository and inherits its public visibility: `docker compose up` pulls
the images without `docker login`, and no setting needs to change on GHCR. After the first
Release that pushes the `-demo` package, confirm that this package is public: an anonymous
`docker pull` of it must succeed. If a pull fails with `unauthorized` or `denied`, check the
visibility in the package settings on GitHub.

The workflow runs:

- on `release: published`, when a Release is published by hand;
- on `workflow_dispatch` with a `release_tag` input, to rebuild the image of an existing Release
  (`gh workflow run cd.yml -f release_tag=v0.1.0`);
- on `workflow_call` with a `release_tag` input. A Release created inside another workflow with
  the default `GITHUB_TOKEN` triggers no `release` event, so the training workflow calls this
  one explicitly.

Every image is built from the code at the Release tag, and each job's summary lists the tags it
pushed. Rebuilding an older Release moves `latest` (and `latest-linear`, when it has a light
image) back to it. A Release older than the demo has no `Dockerfile.demo`, and one older than
the light image has a Dockerfile without the `TAGGERS` build argument: the job for that image
writes a notice, builds and pushes nothing, and ends green, while the full API image is pushed
as usual.

If the jobs fail at `docker/setup-buildx-action` with `429 Too Many Requests` or
`authentication required` while pulling `moby/buildkit`, Docker Hub is rate-limiting the shared
IP addresses of GitHub's runners; nothing was built or pushed. Re-run the failed jobs later
(`gh run rerun <run-id> --failed`): the Release is already published and nothing is retrained.
For v1.2.0 this lasted about 45 minutes.

### Manual release (fallback)

Releases are normally published by the [training workflow](#training-and-releasing). Whenever it
cannot run, a Release is made by hand from a clone on `main`:

```bash
uv sync --extra transformer
uv run so-tagger train                    # artifacts/linear/
uv run so-tagger evaluate                 # metrics/linear-test.json
uv run so-tagger train --tagger transformer      # artifacts/transformer/, about 25 minutes
uv run so-tagger evaluate --tagger transformer   # metrics/transformer-test.json
uv run so-tagger package --release-tag v0.3.0 --metrics metrics/linear-test.json
uv run so-tagger package --release-tag v0.3.0 --tagger transformer \
  --metrics metrics/transformer-test.json
uv run so-tagger release-notes --metrics metrics/linear-test.json \
  --metrics metrics/transformer-test.json --release-tag v0.3.0 > release-notes.md
gh release create v0.3.0 dist/linear-tagger.tar.gz dist/linear-metrics.json \
  dist/transformer-tagger.tar.gz dist/transformer-metrics.json \
  --target main --prerelease --title v0.3.0 --notes-file release-notes.md
```

Publishing the Release starts the [CD workflow](#continuous-delivery), which pushes the images
to GHCR; follow it with `gh run watch`.

## Collecting Questions

`so-tagger collect` grows the raw dataset, `data/stackoverflow_posts.csv`, with real
StackOverflow Questions from the [StackExchange API](https://api.stackexchange.com/docs). It
walks **back in time**: it asks for Questions created before the oldest Question already in the
dataset, newest first, so that the Tag distribution stays close to the one the Taggers were
trained on ([ADR 0006](adr/0006-continuous-collection-and-candidate-comparison.md)). Nothing but
the dataset says where the window starts: run it again and it carries on further back.

### Running it locally

```bash
uv run so-tagger collect                    # default_questions (1,000) more Questions
uv run so-tagger collect --count 300        # a given number
git diff --stat data/                       # the appended rows
```

Then regenerate the split from the Production release's, as described in
[Regenerating the split](#regenerating-the-split), and commit it with the raw dataset.

The settings are in the `[collection]` section of `config.toml`, whose comments give the
reasons for the caps:

| Setting | Value | Meaning |
| --- | --- | --- |
| `default_questions` | 1,000 | Questions collected when `--count` is not given. |
| `max_questions_per_run` | 5,000 | A run asking for more is refused before any request. |
| `max_dataset_questions` | 40,000 | A run that would take the dataset above this is refused before any request: the Transformer tagger takes about 34 ms per training Title and epoch, for up to 10 epochs, and must train within GitHub's 6-hour job limit. Going further needs a new decision (fewer epochs, sampling or a GPU). |
| `min_score` | 1 | Questions scoring below this are skipped. |

What a run does:

- It reads the creation date of the oldest Question in the dataset: post ids grow with creation
  time, so it looks up the 100 smallest post ids in one request and takes the earliest date,
  which survives the oldest Question having been deleted since.
- It requests StackOverflow Questions created before that date, 100 per page, sorted by creation
  date, newest first. The API cannot filter `/questions` by score while sorting by date, so the
  score comes back with each Question and those below `min_score` are dropped on our side. Any
  Tags are kept: the Supported tag cut-off of [ADR 0003](adr/0003-supported-tag-frequency-cutoff.md)
  decides what is learned, in `prepare`, as before.
- Each page ends where the previous one stopped (the window moves, not the page number), until
  enough new Questions are gathered, the API has no older Question, or the daily quota runs out.
  A `backoff` the API returns is waited out before the next request.
- A filter asks for each Question's id, Title, Tags, score and creation date only. Only the id,
  the Title (its HTML entities decoded, `&lt;T&gt;` becoming `<T>`) and the Tags are written:
  one row per Question and Tag, the Tag's position being its index in the Question's Tags. The
  API gives no tag ids, so a Tag the dataset already knows gets its existing `tag_id`, and a new
  Tag gets an **empty** `tag_id`. `prepare` still checks that a Tag name has the same
  `tag_id`, empty or not, on every row, and that no non-empty id names two Tags.
- Rows are **appended** to the CSV, and a post id the dataset already holds is never appended
  again, so `prepare`, `split` and everything after them run unchanged.

It prints how many Questions were asked for, collected and appended, the creation dates the
appended Questions cover and the remaining quota. Collecting fewer than asked prints a warning
with the reason (quota exhausted, throttled, no older Question) and keeps what was collected;
collecting none fails with exit code 1 and leaves the dataset untouched.

`--api-url`, or the `STACKEXCHANGE_API_URL` environment variable, replaces the API base URL,
`https://api.stackexchange.com/2.3`; the tests point it at a local fake server replaying
recorded responses (`tests/fixtures/stackexchange/`), so no test reaches the real API.

### Regenerating the split

The split is append-only ([ADR 0008](adr/0008-append-only-split.md)): it extends the
**Previous split**, the split of the Production release (the latest published Release), so
that the test split never holds a Question the Production release was trained on. Whenever the
raw dataset or `config.toml` changes, regenerate it from that Release's tag:

```bash
production=$(gh release list --json tagName,isLatest --jq '.[] | select(.isLatest) | .tagName')
git fetch origin tag "$production"
previous=$(mktemp -d) && git archive "$production" data/splits | tar -x -C "$previous"
uv run so-tagger prepare && uv run so-tagger split --previous-split "$previous/data/splits"
git add data/ && git commit -m "data: collect Questions and extend the split"
```

Never edit `data/splits/` by hand, and never run `split` with `data/splits/` itself as the
Previous split: the train block of CT reads the Previous split from the Production release's
tag, regenerates the split with `prepare` and `split --previous-split`, and refuses to train if
the result differs from the given files by one byte. Its error prints the commands above
with the tag filled in. With no Release at all (a fresh fork), there is no Previous split: CT
runs a plain `split`, and so should you.

Besides the set sizes, `split --previous-split` prints four counts, for example:

```text
Split into 2961 train, 631 validation, 628 test Questions.
Previous split extended: 4100 kept, 120 new, 0 removed, 0 moved to train by the training coverage rule.
```

| Count | Meaning |
| --- | --- |
| kept | Questions of the Previous split still in the prepared dataset: each one stays in its set. |
| new | Questions absent from the Previous split, an old Question that gained a Supported tag included. Only they are assigned, at the ratios of `[split]`, stratified so that every set moves towards its share of each Tag over the whole dataset. |
| removed | Questions of the Previous split no longer in the prepared dataset (they lost their last Supported tag): they leave their set. |
| moved | Supported tags absent from train after the new Questions were assigned: for each one, the validation Question with that Tag and the smallest id moved to train. |

`split` fails with `Supported tags only in the test split: <tags>` when a Supported tag is
carried by test Questions only: the test set of the Previous split is never changed, so the
Tag could neither be learned nor be moved to train. Collect more Questions (`so-tagger collect`)
until new ones carry that Tag, then regenerate the split; do not move a Question by hand, which
the reproducibility check would reject.

### The StackExchange key

Without a key the API allows about 300 requests a day per IP address, that is up to 30,000
Questions at 100 per page before the score filter: enough for one run at the per-run cap.
`collect` works without one and warns. A key raises the quota to 10,000 requests a day:

1. Sign in on [Stack Apps](https://stackapps.com/apps/oauth/register) and register an
   application: any name and description; the OAuth domain and application website can be the
   repository's URL, since `collect` never uses OAuth.
2. Copy the **Key** shown on the application's page (not the client secret).
3. Locally, export it: `export STACKEXCHANGE_KEY=...`, then run `collect`. It is sent with every
   request.
4. For the workflows, store it as a repository secret named `STACKEXCHANGE_KEY`:
   **Settings → Secrets and variables → Actions → New repository secret**, or
   `gh secret set STACKEXCHANGE_KEY`.

StackExchange does not consider the key secret (it identifies the application and only raises
the quota); it is stored as a secret for tidiness, and the collector works without it.

### Switching to the most recent Questions

Walking back in time keeps the Tag distribution close to the current dataset's, which keeps the
Candidate-versus-Production release comparison like-for-like. To collect the newest Questions
instead:

- **In the collector** (`src/so_tagger/collection.py`): the window is derived by
  `collection_window_end`, which returns the latest creation date to request, just before the
  oldest Question. Replace it with a window start: the creation date of the **newest** Question
  in the dataset (the largest post ids) plus one second. In `collect_questions`, request
  `fromdate` set to that start instead of `todate`, with `order=asc`, and move `fromdate` to the
  newest creation date of each page instead of moving `todate` back. There is no setting or
  option for it today; if both strategies must coexist, add a `direction` setting to
  `[collection]` and pick the window function from it.
- **In the pipeline** ([#34](https://github.com/thomas-hinton/stackoverflow-tag-prediction/issues/34)):
  nothing else changes, since the window is still derived from the dataset alone. A rejected run
  would still collect the same Questions again, so the pipeline must still refuse to start while
  a `model-rejected` pull request is open. The caps apply unchanged.
- **The consequence**: recent Questions carry recent Tags (new frameworks and versions), so the
  Tag distribution drifts away from the one the Production release was trained on. The new test
  split then holds more Tags the Production release does not know and scores nothing on, so the
  comparison becomes less like-for-like: the Candidate wins more easily on those Tags, and a
  drop on the old Tags can hide behind that gain.

## Training and releasing

The [CT workflow](../.github/workflows/ct.yml) trains both Taggers on GitHub-hosted runners, gates
each one against its own floor and publishes them together as one Release. Nothing depends on
the maintainer's laptop, and every published Tagger is traceable to a commit and its metrics.
Trigger it in the evening from **Actions → CT → Run workflow**, or:

```bash
gh workflow run ct.yml -f version=1.2.0                      # train, gate, release v1.2.0, build its images
gh workflow run ct.yml -f version=1.2.0 -f dry_run=true      # same, without the Release and the images
gh workflow run ct.yml -f version=1.2.0 -f taggers=linear    # debug one Tagger: always a dry run
gh run watch
```

| Input | Meaning |
| --- | --- |
| `version` | Required. The version to release, `MAJOR.MINOR.PATCH` without the `v` (e.g. `0.2.0`); the Release is tagged `v0.2.0`. The run fails at once if it is not semantic versioning or if the tag or Release already exists. |
| `dry_run` | Default `false`. When `true`, every job runs, Release notes included, except the publish block that creates the Release, so the CD workflow does not run either. Use it to try a change before releasing it. |
| `taggers` | Default `both`. `linear` or `transformer` trains that Tagger only, to debug it without waiting for the other. A Release always holds both Taggers, so any value but `both` **forces a dry run**, whatever `dry_run` says. |

A change to the workflow plumbing that does not depend on the Tagger kind (artifacts, verdicts,
summary) can be checked with a `taggers=linear` dry run, which takes a few minutes: the training
matrix runs the same steps for both Taggers.

The next morning, the run has one of two outcomes:

- **success**: a Release `vX.Y.Z` with `linear-tagger.tar.gz`, `linear-metrics.json`,
  `transformer-tagger.tar.gz` and `transformer-metrics.json`, and the image `vX.Y.Z` on GHCR;
- **failure**: the job summary names the Tagger that fell below its floor, or the job that
  failed, and nothing is published.

### Job graph

CT is the manual entry point of two reusable building blocks, which other workflows can call
through `workflow_call`: the **train** block
([`ct-train.yml`](../.github/workflows/ct-train.yml)) and the **publish** block
([`ct-publish.yml`](../.github/workflows/ct-publish.yml)). The publish block can also be launched
by hand on its own, to [republish a Release from a train run](#republishing-a-release-from-a-train-run).

```mermaid
flowchart LR
    dispatch(["workflow_dispatch<br/>version, dry_run, taggers"]) --> inputs["inputs<br/>validate, main only,<br/>one Tagger = dry run"]
    subgraph train ["train block (ct-train.yml): any ref, never releases"]
        prepare["prepare<br/>tag not taken,<br/>reproducibility check"]
        prepare --> linear["train-linear<br/>train, evaluate, package, gate"]
        prepare --> transformer["train-transformer<br/>train, evaluate, package, gate"]
        linear --> results["results<br/>gate verdicts,<br/>Release notes preview"]
        transformer --> results
    end
    inputs --> prepare
    results --> publish{"publish block (ct-publish.yml)<br/>both gates passed,<br/>not a dry run?<br/>renders the Release notes"}
    publish --> deliver["deliver<br/>CD workflow:<br/>image vX.Y.Z on GHCR"]
    linear -.-> taggerArtifacts[("Tagger artifacts<br/>&lt;kind&gt;-tagger-vX.Y.Z")]
    transformer -.-> taggerArtifacts
    linear -.-> verdictArtifacts[("Verdict artifacts<br/>&lt;kind&gt;-verdict-vX.Y.Z")]
    transformer -.-> verdictArtifacts
    verdictArtifacts -.-> results
    verdictArtifacts -.-> summary["summary<br/>metrics, gate results,<br/>Release link"]
    taggerArtifacts -.-> publish
```

*The two training jobs run side by side; the publish block runs only when the whole train block
succeeded, and the image is built only from a published Release. A job downloads only what it
reads: **results** and **summary** read the small verdict artifacts, the publish block the Tagger
artifacts.*

1. **inputs** validates the inputs (semantic versioning, `main` unless a dry run) and forces a
   dry run when only one Tagger is trained.
2. The **train** block runs on any ref, a pull request branch included, and never creates a tag
   or a Release:
   - **prepare** checks that the tag and Release are not taken, then regenerates the split from
     the committed raw dataset and `config.toml` with `prepare` and `split --previous-split`,
     the Previous split being read from the Production release's tag (a plain `split` when
     there is no Release): the run fails if the result differs from the given `data/splits/`, or
     if there is none. See
     [Regenerating the split](#regenerating-the-split). A caller that has not committed its data
     hands it over as an artifact of the run holding the content of `data/`, named by the
     optional `data_artifact` input: it replaces the committed data, under the same check. CT
     never does, the [pipeline](#the-automated-pipeline)'s dry run does.
   - **train-linear** and **train-transformer** run in parallel on the commit **prepare**
     resolved. Each one trains its Tagger, evaluates it on the test split, packages the Release
     assets and runs the quality gate: `so-tagger gate` compares the test micro-F1 with the floor
     of the Tagger kind in `[quality_gate.min_test_micro_f1]` of `config.toml` (see
     [Quality-gate floors](#quality-gate-floors)). One Tagger failing does not stop the other, so
     every run gives both verdicts. Each job uploads two workflow artifacts, even when it fails
     or times out: `<kind>-tagger-vX.Y.Z` (the packaged Tagger, its metrics file and the gate
     result) and `<kind>-verdict-vX.Y.Z` (the metrics file and the gate result and verdict
     only, a few kilobytes).
   - **results** runs unless the run is cancelled: it reads each Tagger's gate verdict
     (`passed`, `failed` or `not-run`) from the verdict artifacts only, with a 3-minute timeout
     on their download, so a slow download of the Transformer tagger (about 247 MB) cannot
     cancel it. A Tagger the run did not request, or that stopped before the gate, is `not-run`;
     a requested Tagger whose verdict artifact is missing fails the job (see
     [Reading a failed run](#reading-a-failed-run)). When every Tagger trained
     and passed its gate, previews the [Release notes](#release-notes) in its job summary, so
     that a dry run can be read before anything is released.

   Its outputs are the run id holding the artifacts, the commit trained on, the result of
   **prepare** and both gate verdicts.
3. The **publish** block runs only when the train block succeeded and the run is not a dry run.
   Given the run id, the Release tag and a target commit, it downloads that run's Tagger
   artifacts (`*-tagger-vX.Y.Z` only),
   renders the [Release notes](#release-notes) from the template of the target commit and
   creates the Release on the target commit with the four assets. It refuses a commit that is
   not on `main`, a tag or Release that already exists, and artifacts missing either Tagger. It
   uses the default `GITHUB_TOKEN`, so no `release` event fires.
4. **deliver** calls the [CD workflow](#continuous-delivery), which builds, smoke-tests and
   pushes the full image (`vX.Y.Z`, `latest`) and the light image (`vX.Y.Z-linear`,
   `latest-linear`) to GHCR.
5. **summary** always runs last: its job summary shows both Taggers' headline metrics, their
   gate results and the Release link. It reads the verdict artifacts only, with the same short
   timeout, and still writes the summary when their download fails.

The blocks declare no concurrency group of their own: a called workflow declaring its caller's
group deadlocks. Every workflow calling them holds the `ct` group without cancelling a run in
progress, so two trainings never overlap.

The **train-transformer** job fine-tunes DistilBERT on CPU, so it is long. It has a 330-minute
timeout, within GitHub's 6-hour job limit. It caches the `uv` environment and the Hugging Face
checkpoint between runs. It gives PyTorch one thread per physical core of the runner through
`SO_TAGGER_TORCH_THREADS`, the environment variable of `train --torch-threads`: on a 4-vCPU
runner with 2 cores, an epoch took 98 s on 2 threads and 168 s on 4 on the same runner model.
The issue asked for one thread per CPU; one per physical core is used instead because it is
faster. It logs its progress every 50 steps and after every epoch, so the run can be followed
live with `gh run watch` or in the job log.

Hosted runners do not all have the same CPU, so the Transformer tagger's training time **and its
scores** vary from run to run, even with the same thread count: the first runs gave a test
micro-F1 of 0.512 in 16 min and of 0.490 in 26 min. The Linear tagger gives the same scores on
every run.

| Job | Expected duration on a GitHub-hosted runner (measured on the first runs) |
| --- | --- |
| prepare | about 20 s |
| train-linear | about 25 s |
| train-transformer | 16 to 27 min, depending on the runner (10 epochs of 180 steps, 95 to 155 s each) |
| release, summary | about 30 s |
| deliver (CD) | 2 to 6 min |

### Release notes

The notes of every Release are rendered by `so-tagger release-notes` from one versioned
template, [`src/so_tagger/templates/release-notes.md`](../src/so_tagger/templates/release-notes.md):
the layout is changed there, in a reviewed commit, never in a workflow. The publish block
renders them for every Release, whether a manual CT run or the pipeline calls it.

The template is Markdown with `{{name}}` placeholders and `{{#name}}` ... `{{/name}}` optional
sections, kept only when `name` has a value (syntax in `src/so_tagger/template.py`). An unknown
name, a placeholder left unfilled or a template that does not parse fails the command, with the
template's line, and no Release is created with broken notes. Each part of the notes comes from:

| Part | Placeholders | Filled from |
| --- | --- | --- |
| Version heading | `release_tag` | `--release-tag` |
| Taggers side by side | `taggers_title`, `split`, `metrics_table`, `frequency_cutoff`, `n_supported_tags`, `dataset_sizes`, `commit` | the `--metrics` files, always |
| Links | `run_url`, `pull_request_url` | `--run-url`, `--pull-request-url` |
| Quality gate | `quality_gate_table` | the `--metrics` files and the floors of `--config`, always |
| Data and comparison (pipeline only) | `comparison` (the section), `data_table`, `added_tags`, `removed_tags`, `production_version`, `comparison_verdict`, `n_test_questions`, `candidate_supported_tags`, `tolerance`, `comparison_table` | `--comparison`, the [comparison file](metrics.md#comparison-file-schema_version-1) written by `compare` |
| Raw dataset row of `data_table` (pipeline only) | none: a row "Questions in the raw dataset" of `data_table`, before the collection for the Production release and after it for this Release | `--data-stats`, the [data statistics file](metrics.md#data-statistics-file-schema_version-1) written by `collect --data-stats`; it needs `--comparison` |
| Images | `images` | `--repository` with `--release-tag`: the three images CD publishes |
| Public demo | `demo_url` | `--demo-url` |

`data_table` always holds the "Questions trained and tuned on" (train plus validation) and
"Supported tags" rows. With `--data-stats`, a first row "Questions in the raw dataset" is added;
without it, the notes are exactly those rendered before the option existed.

A Release launched by hand from CT has no comparison file: its notes have no data or comparison
section. The publish block takes the comparison artifact (holding `comparison.json` at its root),
the data statistics artifact (holding `data-stats.json` at its root), the pull request and the
demo URL through its optional `comparison_artifact`, `data_stats_artifact`, `pull_request_url` and
`demo_url` inputs; no workflow passes them yet, the [pipeline](#the-automated-pipeline)'s real run
will.

```bash
uv run so-tagger release-notes --metrics metrics/linear-test.json \
  --metrics metrics/transformer-test.json --release-tag v1.4.0 \
  --comparison metrics/comparison.json --data-stats metrics/data-stats.json \
  --repository thomas-hinton/stackoverflow-tag-prediction
```

### Republishing a Release from a train run

When a run trained and gated both Taggers but the Release was not created (the publication
failed after the merge, for example), launch the publish block by hand on the artifacts of that
run, without retraining:

```bash
gh workflow run ct-publish.yml -f run_id=<train run id> -f release_tag=vX.Y.Z -f target=<full SHA on main>
# a pipeline run also passes its notes' pipeline sections:
#   -f comparison_artifact=pipeline-comparison-vX.Y.Z -f data_stats_artifact=pipeline-data-stats-vX.Y.Z
#   -f pull_request_url=... -f demo_url=...
gh run watch
```

It takes the same inputs as when CT or the pipeline calls it, and keeps every check: the tag
format, a full SHA, a numeric run id, a target on `main`, a tag and a Release not taken, and both
Taggers' artifacts found in that run. It creates the Release with the default token, so no
`release` event fires: then launch CD (`gh workflow run cd.yml -f release_tag=vX.Y.Z`) and, for
the public demo, the [Render deployment](#7-updating) by hand.

- **Never while a pipeline or CT run is in progress.** The publish block declares no
  concurrency group (its callers hold `ct`, and declaring it would deadlock them), so nothing
  stops a manual launch from racing a run that publishes too.
- **Only within the artifact retention period.** GitHub deletes a run's artifacts after the
  repository's retention period, 90 days here (**Settings → Actions → General → Artifact and
  log retention**). Past it, the Taggers are gone and the only way is to train again.

### Quality-gate floors

Each Tagger kind has its own floor on the test micro-F1 in `[quality_gate.min_test_micro_f1]`
of `config.toml`. The floors follow one rule, recorded next to them with the scores they come
from:

> **floor = lowest test micro-F1 observed on the CT runs - 0.03, rounded down to two decimals**

A floor must catch a real regression without failing on ordinary run-to-run noise, so the
margin was chosen after measuring that noise:

| Tagger | Test micro-F1 observed | Run-to-run noise | Floor |
| --- | --- | --- | --- |
| Linear | 0.5085 on 4 CT runs, and on 5 local runs with different seeds | none: liblinear reaches the same optimum whatever the seed | **0.47** |
| Transformer | 0.5124, 0.5124, 0.5013 and 0.4900 on 4 CT runs | up to 0.022: the runner's CPU and the thread count change the result | **0.45** |

The gate reads only the test micro-F1. For reference, the same runs gave a macro-F1 of 0.463
(Linear) and 0.342 to 0.374 (Transformer), and a validation micro-F1 of 0.523 (Linear) and 0.525
to 0.531 at the Transformer's kept epoch.

The 0.03 margin is larger than the noise of either Tagger, so a Tagger that trains as usual
passes with room to spare. After rounding down, each floor sits about 0.04 below the lowest
score observed for its kind: a change that costs that much micro-F1 fails the gate, and so does
a grossly broken run, such as a Transformer stuck on the "predict the Tag frequencies" plateau
(validation micro-F1 0.13, see `config.toml`). Validation micro-F1 also shows that the
Transformer's score does not hang on a lucky epoch: it plateaus from epoch 8, between 0.519 and
0.531, on the 3 runs whose epochs were checked.

When a change is meant to improve a Tagger, apply the rule again to the new scores in the same
pull request, so that the floor follows the Tagger and a later regression is caught. Four
Transformer runs are a thin sample: if a run that trained correctly falls below its floor
because a runner scores lower than any seen so far, add its score to the observed ones in
`config.toml` and apply the rule again.

### Comparing a Candidate with the Production release

Before a Candidate (Taggers trained on a grown dataset) is published, `so-tagger compare`
checks that each of its Taggers is not worse than the same kind in the Production release (the
latest published Release), both measured on the Candidate's test split; see the
[comparison file](metrics.md#comparison-file-schema_version-1) and
[ADR 0006](adr/0006-continuous-collection-and-candidate-comparison.md). To reproduce a verdict
locally, extract the Production release's archives next to the Candidate's Taggers:

```bash
for kind in linear transformer; do
  gh release download v1.2.0 --pattern "$kind-tagger.tar.gz" --dir production
  mkdir -p "production/$kind" && tar -xzf "production/$kind-tagger.tar.gz" -C "production/$kind"
done
uv run so-tagger compare --production-dir production   # Candidate in artifacts/<kind>
```

The tolerance, `[comparison] tolerance` in `config.toml`, is 0.01: the Candidate passes when
its micro-F1 reaches the Production release's minus 0.01. Its comment there says what noise it
absorbs.

### The automated pipeline

The [pipeline workflow](../.github/workflows/pipeline.yml) chains everything above, from a number
of Questions to collect to the verdict on the Candidate trained on the grown dataset. It has two
modes:

- the **dry run** writes nothing to the repository: everything it makes is left in the run's
  artifacts;
- the **real run** opens a pull request with the grown data, trains the Candidate on it, commits
  the regenerated documentation, waits for CI, and rejects the pull request when the Candidate or
  CI fails. It stops at that verdict: nothing is merged, released or deployed yet, even when the
  Candidate passed.

Launch it from **Actions → Pipeline → Run workflow**, or:

```bash
gh workflow run pipeline.yml                      # dry run, default_questions (1,000) more Questions
gh workflow run pipeline.yml -f n_questions=200   # dry run, a given number
gh workflow run pipeline.yml -f dry_run=false     # real run; needs the PIPELINE_TOKEN secret
```

| Input | Meaning |
| --- | --- |
| `n_questions` | Questions to collect; empty for `default_questions` of `config.toml`. A number above a cap of `[collection]` is refused before anything else. |
| `dry_run` | Default `true`; uncheck it for a real run. CT's `dry_run` defaults to `false`: here, writing to the repository must be an explicit choice. |

```mermaid
flowchart LR
    dispatch(["workflow_dispatch<br/>n_questions, dry_run"]) --> collect["collect<br/>caps, next version,<br/>collect, prepare, split"]
    collect ==>|"real run:<br/>first commit"| pr[["pull request<br/>pipeline/vX.Y.Z"]]
    collect --> train["train block (ct-train.yml)<br/>check the split, train,<br/>evaluate, package, gate"]
    train --> compare["compare<br/>Candidate against the<br/>Production release"]
    train --> docs["docs<br/>so-tagger docs with the<br/>Candidate's metrics"]
    docs ==>|"real run:<br/>second commit"| pr
    docs -->|real run| wait["wait-ci<br/>the ci check of<br/>the second commit"]
    compare --> verdict["verdict<br/>passed, rejected<br/>or error"]
    docs --> verdict
    wait --> verdict
    verdict ==>|"rejected real run:<br/>label and comment"| pr
    verdict --> summary["summary"]
    collect -.-> data[("pipeline-data-vX.Y.Z")]
    collect -.-> stats[("pipeline-data-stats-vX.Y.Z")]
    data -.-> train
    data -.-> compare
    release[("Production release<br/>split and Taggers")] -.-> collect
    release -.-> train
    release -.-> compare
    compare -.-> comparison[("pipeline-comparison-vX.Y.Z")]
    docs -.-> documentation[("pipeline-docs-vX.Y.Z")]
```

*Look at the thick arrows: they are what a real run writes to its pull request. A dry run has
none of them, so its grown data reaches the train block as an artifact. The Production release is
read three times: by collect to extend its split, by the train block to check that extension, and
by compare for its Taggers.*

1. **collect** checks the inputs and both caps (`so-tagger collect --check-only`), computes the
   version with `so-tagger next-version` (a MINOR bump of the Production release: `v1.2.0` gives
   `1.3.0`; PATCH and MAJOR versions stay manual, through CT), then runs `collect`, which also
   writes the [data statistics file](metrics.md#data-statistics-file-schema_version-1) (the raw
   Questions before and after the collection), counts the Questions of the grown raw dataset with
   `so-tagger raw-questions`, and runs `prepare` and `split --previous-split`. It needs a
   published Release: with none, there is nothing to compare a Candidate with, and the first one
   comes from CT. The [StackExchange key](#the-stackexchange-key) is optional. A real run also makes
   its [start checks](#start-checks-of-a-real-run) before collecting, and opens its
   [pull request](#the-pull-request-of-a-real-run) at the end of the job.
2. **train** calls the CT train block: on that data in a dry run, on the head commit of the pull
   request in a real run. The Candidate is trained once.
3. **compare** runs [`so-tagger compare`](#comparing-a-candidate-with-the-production-release)
   against the Taggers of the Production release, and fails when one of the Candidate's is worse.
4. **docs** regenerates the [generated blocks](development.md#generated-documentation-blocks) for
   the computed version, quoting the size of the grown raw dataset (`--raw-questions`). It comes
   after the training because those blocks quote the Candidate's metrics. A real run commits the
   result to the pull request, whatever the gates and the comparison say.
5. **wait-ci** (real run only) waits for the `ci` check of that second commit, at most 30 minutes
   after its push. A check that has not appeared after 5 minutes is `missing`. The CI of the first
   commit does not count, even when the second push cancels it.
6. **verdict** always runs. It classifies the [outcome of the run](#outcome-of-a-pipeline-run) with
   `so-tagger outcome`. In a real run, it also labels and comments on a rejected pull request, and
   fails unless the Candidate passed.
7. **summary** always runs. It opens with the [outcome of the run](#outcome-of-a-pipeline-run) and
   its causes, says whether the run was a dry run or a real one, the launching branch when it is
   not `main`, and, for a real run, the pull request and the conclusion of its CI. Then come the
   version, the Questions asked for, collected and appended, the raw Questions before and after
   the collection, each quality-gate verdict, and the comparison with both micro-F1 side by side.
   When the comparison crashed or never ran, it shows the micro-F1 of each of the Candidate's
   Taggers that was evaluated, and "not compared" for the Production release.

**compare** and **docs** also run when a Tagger failed its quality gate, so that a run gives every
verdict. They are skipped when a Tagger never reached its gate: a real run then commits no
documentation, waits for no CI and cannot pass.

The run is green only when both gates and the comparison pass and, in a real run, CI too. Its
artifacts are kept either way:

| Artifact | Content |
| --- | --- |
| `pipeline-data-vX.Y.Z` | The content of `data/`: the grown raw dataset, the prepared data and the split. |
| `pipeline-data-stats-vX.Y.Z` | `data-stats.json`, the [data statistics file](metrics.md#data-statistics-file-schema_version-1). The publish block takes it as `data_stats_artifact`. |
| `<kind>-tagger-vX.Y.Z`, `<kind>-verdict-vX.Y.Z` | The Candidate's Taggers, metrics files and gate results, as in a CT run. |
| `pipeline-comparison-vX.Y.Z` | `comparison.json` and `comparison.md`. |
| `pipeline-docs-vX.Y.Z` | The README, the report with its charts and metrics files, and this guide, regenerated. |

The commit recorded in a dry run's metrics files is the one the run was launched on: it holds the
code, not the grown data. A real run's is the first commit of its pull request, which holds both.
The pipeline holds the `ct` concurrency group, so a pipeline run and a
CT run never overlap: the later one waits. GitHub keeps a single run waiting per group: launching a
third one cancels the one that was waiting, never the one in progress.

### Start checks of a real run

Before collecting anything, a real run:

1. fails when the `PIPELINE_TOKEN` secret is not set ([the pipeline token](#the-pipeline-token));
2. refuses to start while an open pull request is labelled `model-rejected`, and links it: it would
   collect the same Questions again ([a rejected pull request](#a-rejected-pull-request)). A dry
   run still starts, since it writes nothing;
3. closes every other open pull request labelled `pipeline`, with a comment linking the run that
   left it and the one that replaces it, and deletes its `pipeline/` branch. The `ct` concurrency
   group keeps any other pipeline run out, so such a pull request is always a leftover;
4. deletes a leftover branch `pipeline/vX.Y.Z` of the version it computed, when no pull request is
   open on it.

### The pull request of a real run

A real run creates the branch `pipeline/vX.Y.Z` from the commit it was launched on and opens a pull
request against `main`, labelled `pipeline`, titled for example `chore(data): add 1,000 Questions
for v1.6.0`. The run creates both labels, `pipeline` and `model-rejected`, when they do not exist.
Do not put the `pipeline` label on your own pull requests: the next real run would close them.

1. The first commit holds the raw dataset and the split. The Candidate is trained on it.
   `data/prepared/` is not committed: git ignores it, and `so-tagger prepare` makes it again.
2. The second holds the regenerated documentation, with the Candidate's metrics.

A real run can be launched from any branch, to try a change of the pipeline itself, but **only a run
launched from `main` may ever merge**. Launched from another branch, its pull request also carries
that branch's changes, and says so; a Candidate that passes stops there with the notice "real runs
merge only from main".

### The pipeline token

GitHub starts no workflow on what the default token pushes, so CI would never run on the
pipeline's pull request. A real run therefore uses a fine-grained personal access token, stored as
the `PIPELINE_TOKEN` secret, only to push and delete its branches, to create its labels, and to
open, label, comment on and close pull requests. To create it:

1. On GitHub, **Settings → Developer settings → Personal access tokens → Fine-grained tokens →
   Generate new token**.
2. **Repository access**: *Only select repositories*, this one alone.
3. **Repository permissions**, all *Read and write*: **Contents** (push the branch), **Issues**
   (labels and comments go through the issues API), **Pull requests**, and **Workflows** (a branch
   that changes a workflow file cannot be pushed without it).
4. Choose an expiration date and note it: the token stops working that day.
5. Store it: **Settings → Secrets and variables → Actions → New repository secret**, or
   `gh secret set PIPELINE_TOKEN`.

To renew it, open the token on the same page, click **Regenerate token**, and store the new value
under the same name. An expired or misconfigured token shows up as a failed **Close what earlier
runs left open**, **Open the pull request** or **Commit the documentation to the pull request**
step, or as a `ci` check that never appears.

### Outcome of a pipeline run

A red run does not say whether the Candidate is bad or the infrastructure failed: `so-tagger
compare`, for one, exits with code 1 both when a Tagger regresses and when it crashes. The outcome
at the top of the pipeline's summary does:

| Outcome | What happened | What to do | Exit code |
| --- | --- | --- | --- |
| `passed` | Both quality gates and the comparison passed and, in a real run, CI too. | The Candidate is good to publish. The run stops there: a dry run published nothing, and a real run does not merge yet. Its pull request stays open without the `model-rejected` label and the next real run closes it. | 0 |
| `rejected` | A quality gate, the comparison or CI failed. Every cause is listed. | Read the causes, then decide what to do with the data, the Tagger or the floor. Relaunch as is only when the Transformer tagger alone misses by about its run-to-run noise, up to 0.022 ([ADR 0006](adr/0006-continuous-collection-and-candidate-comparison.md)). If CI is the only cause, the Candidate itself may be good: the cause says whether the gates and the comparison passed. A real run fails and leaves [a rejected pull request](#a-rejected-pull-request). | 3 |
| `error` | Nothing failed on its merits, but a verdict is missing or unreadable: a job crashed, timed out or was cancelled, or an artifact was lost. It says nothing about the Candidate. | Open the log of the job the cause points to, then launch the pipeline again. A real run fails and leaves its pull request open, without the `model-rejected` label or a comment: the next real run closes it. | 4 |

A rejection that is established wins over missing evidence: a Tagger that failed its gate is
rejected even when the comparison crashed. The missing evidence is then listed after the causes.
The outcome judges the Candidate, not every job: a dry run can be `passed` and still red
because the **docs** job failed. In a real run that is an `error`, since CI had nothing to check.

To run the command locally, give it the gate verdicts of the run's summary and the comparison file
of its `pipeline-comparison-vX.Y.Z` artifact:

```bash
gh run download RUN_ID --name pipeline-comparison-vX.Y.Z --dir comparison
uv run so-tagger outcome --linear-gate passed --transformer-gate failed \
  --comparison comparison/comparison.json
```

```text
rejected
Quality gate: the transformer Tagger failed.
```

The first line is the outcome, for scripts; the causes follow, one per line. `--markdown FILE` also
writes both as Markdown. `--ci` adds the conclusion of a pull request's `ci` check (`success`,
`failure`, `cancelled`, `timed-out` or `missing`); without it, CI is not part of the verdict, as in
a dry run. A script must treat any exit code other than 0 and 3 as an error: a crash of the command
itself exits with code 1 and a bad call, such as an unknown `--ci` conclusion, with code 2, never
with the code of an outcome.

### A rejected pull request

The pull request of a rejected real run stays open with the `model-rejected` label and a comment:
every cause, the comparison table (or the quality-gate table when nothing was compared), and a link
to the run. Its second commit shows what the documentation of the Release would have looked like.
No real run starts while it is open. Either:

- **drop the batch**: close the pull request. The next real run collects the same Questions again
  from the data on `main`, so change something first (a larger `n_questions`, for example);
- **fix the cause**, in the Tagger, the configuration or the code, in a pull request of its own;
  once it is on `main`, close the rejected one and launch the pipeline again.

The next real run of that version deletes the branch of the closed pull request.

### Reading a failed run

For a pipeline run, read the [outcome](#outcome-of-a-pipeline-run) at the top of the summary
first: `rejected` is a verdict to act on, `error` an infrastructure failure to relaunch. The rest
of this section explains the causes, for CT and pipeline runs alike.

Open the run's **summary**. Its table has one row per Tagger:

- `Quality gate failed for the transformer Tagger: test micro-F1 0.1234 is below the floor
  0.2000 (difference -0.0766).` means that Tagger trained correctly but scored below its floor.
  The publish block is skipped, so nothing is published. Download its workflow artifact
  (`transformer-tagger-vX.Y.Z`: the packaged Tagger, its metrics file and the gate result) to
  inspect it, then fix the Tagger or, if the floor is wrong, the floor in `config.toml`.
- `not reached: see the failed step` or `not run, or stopped before evaluation` means a job
  failed before the gate (training error, timeout): open that job's log.
- If **inputs** or the train block's **prepare** failed, no Tagger was trained: the inputs were
  rejected, the tag is taken or the split is not reproducible, and the error annotation says
  which.
- `The transformer Tagger has no verdict artifact transformer-verdict-vX.Y.Z: its verdict cannot
  be read.` on the **results** job means the verdict of a requested Tagger is unknown: an
  infrastructure failure (the upload or the download of the artifact failed), not a rejected
  Candidate. Check the upload steps of that Tagger's training job, then launch the run again.

Whatever the outcome, each training job uploads what it produced as two workflow artifacts:
`<kind>-tagger-vX.Y.Z` (the packaged Tagger, its metrics file and the gate result), which the
publish block reads, and `<kind>-verdict-vX.Y.Z` (the metrics file and the gate result and
verdict), which **results** and **summary** read. Published Releases appear on the
[Releases page](https://github.com/thomas-hinton/stackoverflow-tag-prediction/releases) and
their images on the GHCR package of the repository.

Only one training run executes at a time: a second run waits for the first to finish. When the
workflow cannot run, use the [manual release](#manual-release-fallback).

The gate and the notes also run locally:

```bash
uv run so-tagger gate                     # checks metrics/linear-test.json; exit code 1 below the floor
uv run so-tagger gate --tagger transformer
uv run so-tagger release-notes --metrics metrics/linear-test.json --metrics metrics/transformer-test.json
```
